"""Build the five paper Grids together from a single verified MSE master."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from mars_currents import config as cfg
from mars_currents.grid import Grid

if __package__:
    from . import build_pdyn_grids as pdyn
    from .build_master_mse import ABERRATION_DEG, MSE, RADIUS_KM
    from .run_files import sha256, write_manifest
else:  # Running the file directly from an editor
    import build_pdyn_grids as pdyn
    from build_master_mse import ABERRATION_DEG, MSE, RADIUS_KM
    from run_files import sha256, write_manifest

# Geometry of the five archived paper Grids. r_lim specifies shell centres.
GEOMETRY = dict(
    dr=0.04, dth_deg=10, dphi_deg=18, r_lim=(1.055, 2.9), radius_km=RADIUS_KM
)
PRESSURES = ("low_pdyn", "intermediate_pdyn", "high_pdyn")
POPULATIONS = ("all", "NH", *PRESSURES)
DEFAULT_SAMPLE_STRIDE = 20
DEFAULT_RADIAL_SPACING_KM = 75.0
DEFAULT_INNER_ALTITUDE_KM = 125.0


def radial_geometry(radial_spacing_km, inner_altitude_km=None):
    """Set the inner edge and use whole shells up to the nearest outer edge."""
    if radial_spacing_km is None and inner_altitude_km is None:
        return GEOMETRY
    old_dr = GEOMETRY["dr"]
    radius_km = GEOMETRY["radius_km"]
    dr = old_dr if radial_spacing_km is None else radial_spacing_km / radius_km
    if not np.isfinite(dr) or dr <= 0:
        raise ValueError("Radial spacing must be finite and positive")
    first, limit = GEOMETRY["r_lim"]
    inner_edge = first - old_dr / 2
    if inner_altitude_km is not None:
        if not np.isfinite(inner_altitude_km) or inner_altitude_km < 0:
            raise ValueError("Inner altitude must be finite and nonnegative")
        inner_edge = 1 + inner_altitude_km / radius_km
    outer_edge = np.arange(first, limit + old_dr, old_dr)[-1] + old_dr / 2
    shells = round((outer_edge - inner_edge) / dr)
    if shells < 3:
        raise ValueError("Radial spacing must leave at least three shells")
    # Grid steps through centres strictly below r_lim[1] + dr. Position that
    # stop halfway between the final requested centre and the next one.
    return {
        **GEOMETRY,
        "dr": dr,
        "r_lim": (inner_edge + dr / 2, inner_edge + (shells - 1) * dr),
    }


def select(frame, grid, driver, quartiles):
    """Apply the common domain once. Pressure and geographic north are independent."""
    inside = frame.R_mse.between(
        grid.r_bins[0], grid.r[-1] + grid.dr / 2, inclusive="right"
    )
    inside &= (frame.th_mse > grid.th_bins[0]) & (frame.phi_mse > grid.phi_bins[0])
    rows = frame.loc[frame.valid_mse & inside]
    pressure = pdyn.pressure_at_mag_times(rows.time, driver)
    groups = pdyn.pressure_masks(pressure, quartiles)
    masks = {"all": np.ones(len(rows), bool), "NH": rows.Z_iau_mars.to_numpy() > 0}
    masks.update({name + "_pdyn": mask for name, mask in groups.items()})
    labels = rows[["file_id", "row", "time"]].copy()
    labels["NH"] = masks["NH"]
    labels["p_dyn_npa"] = pressure
    labels["pressure_group"] = np.select(
        list(groups.values()), list(groups), default="unknown"
    )
    return rows, labels, masks


def master_sections(master, workers):
    """Split this numeric CSV only between complete measurement records."""
    size = master.stat().st_size
    with master.open("rb") as stream:
        header = stream.readline()
        start = len(header)
        for i in range(1, workers + 1):
            stream.seek(size * i // workers)
            stream.readline()
            stop = stream.tell()
            if start < stop:
                yield header, start, stop
                start = stop


def read_section(master, section):
    """Read bounded blocks from a section, retaining the original column names."""
    header, start, stop = section
    columns = ["file_id", "row", "time", "Z_iau_mars", "valid_mse", *MSE]
    with master.open("rb") as stream:
        stream.seek(start)
        while stream.tell() < stop:
            data = stream.read(min(64 * 1024**2, stop - stream.tell()))
            if not data.endswith(b"\n") and stream.tell() < stop:
                data += stream.readline()
            yield pd.read_csv(BytesIO(header + data), usecols=columns)


def select_section(
    master, section, driver, quartiles, scratch, sample_stride, geometry
):
    """Write one part of the membership ledger and its temporary vectors."""
    grid = Grid(**geometry)
    counts = {
        name: np.zeros(grid.shape, dtype=np.int64) for name in (*POPULATIONS, "unknown")
    }
    blocks = []
    scratch.mkdir()
    part = scratch / "membership.csv"
    with part.open("x") as ledger:
        for i, frame in enumerate(read_section(master, section)):
            # Use original daily record numbers, before validity and spatial cuts.
            # This keeps the same phase across CSV blocks and worker boundaries.
            if sample_stride > 1:
                frame = frame.loc[frame["row"] % sample_stride == 0]
            rows, labels, masks = select(frame, grid, driver, quartiles)
            labels.to_csv(ledger, header=i == 0, index=False)
            if rows.empty:
                continue
            # Grid arrays are ordered (phi, theta, radius), indexed from zero.
            r, theta, phi = grid.bin_indices(rows)
            indices = (phi - 1, theta - 1, r - 1)
            masks["unknown"] = labels.p_dyn_npa.isna().to_numpy()
            for name, mask in masks.items():
                np.add.at(counts[name], indices, mask)
            path = scratch / f"block_{i}.npz"
            np.savez(path, vectors=rows[MSE].to_numpy(), **masks)
            blocks.append(path)
    return part, blocks, counts


def prepare_selections(
    master,
    driver,
    quartiles,
    scratch,
    output,
    workers=1,
    sample_stride=1,
    *,
    geometry=None,
):
    """Join independently selected sections in their original time order."""
    sections = list(master_sections(master, workers))
    if geometry is None:
        geometry = GEOMETRY
    if workers == 1:
        parts = [
            select_section(
                master,
                sections[0],
                driver,
                quartiles,
                scratch / "0",
                sample_stride,
                geometry,
            )
        ]
    else:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(
                    select_section,
                    master,
                    section,
                    driver,
                    quartiles,
                    scratch / str(i),
                    sample_stride,
                    geometry,
                )
                for i, section in enumerate(sections)
            ]
            parts = [job.result() for job in jobs]
    blocks = []
    counts = {name: 0 for name in (*POPULATIONS, "unknown")}
    with (output / "membership.csv").open("xb") as ledger:
        for i, (path, vectors, totals) in enumerate(parts):
            with path.open("rb") as part:
                if i:
                    part.readline()  # Keep the header only once.
                copyfileobj(part, ledger)
            blocks.extend(vectors)
            for name in counts:
                counts[name] += totals[name]
    if (counts["NH"] > counts["all"]).any():
        raise ValueError("NH exceeds All")
    if not np.array_equal(
        sum(counts[key] for key in PRESSURES) + counts["unknown"], counts["all"]
    ):
        raise ValueError("Pressure groups and unknowns do not partition All")
    return blocks, counts


def selected_frames(blocks, name):
    for path in blocks:
        with np.load(path) as block:
            yield pd.DataFrame(block["vectors"][block[name]], columns=MSE)


def build(
    run,
    workers=1,
    sample_stride=DEFAULT_SAMPLE_STRIDE,
    radial_spacing_km=DEFAULT_RADIAL_SPACING_KM,
    inner_altitude_km=DEFAULT_INNER_ALTITUDE_KM,
):
    if workers < 1:
        raise ValueError("Choose at least one worker")
    geometry = radial_geometry(radial_spacing_km, inner_altitude_km)
    master = run / "master.csv"
    metadata = json.loads((run / "master.json").read_text())
    if sample_stride < 1:
        raise ValueError("Choose a positive sample stride")
    if sample_stride > 1 and metadata.get("stride") != 1:
        raise ValueError("Post-rotation sampling requires a stride-1 master")
    if (run / "grids").exists():
        raise FileExistsError(f"Grids already exist in {run}")
    if (
        metadata["radius_km"] != RADIUS_KM
        or metadata["aberration_deg"] != ABERRATION_DEG
    ):
        raise ValueError("Unexpected master radius or aberration")
    if sha256(master) != metadata["master_sha256"]:
        raise ValueError("Master checksum does not match master.json")
    drivers = pdyn.drivers_for_master(metadata)
    _, quartiles = pdyn.pressure_groups(drivers.p_dyn)
    series = pdyn.pressure_series(drivers)
    print("Driver quartiles (nPa)", quartiles)
    record = dict(
        geometry=geometry,
        radial_spacing_km=geometry["dr"] * geometry["radius_km"],
        workers=workers,
        post_rotation_stride=sample_stride,
        keep_measurements=False,
        master_sha256=metadata["master_sha256"],
        master_manifest_sha256=sha256(run / "master.json"),
        driver=str(pdyn.SOLAR_WIND_FILE),
        driver_sha256=sha256(pdyn.SOLAR_WIND_FILE),
        driver_et=[series.index.min(), series.index.max()],
        quartiles_npa=quartiles,
        pressure_method="median_unbiased driver quartiles, linear interpolation, no extrapolation, inclusive IQR",
        outputs={},
        finite_current_cells={},
    )
    # Publish only a complete set. Never mix a new Grid with a previous run.
    with TemporaryDirectory(dir=run) as tmp:
        scratch = Path(tmp)
        output = scratch / "grids"
        output.mkdir()
        blocks, counts = prepare_selections(
            master,
            series,
            quartiles,
            scratch,
            output,
            workers,
            sample_stride,
            geometry=geometry,
        )
        record["counts"] = {k: int(v.sum()) for k, v in counts.items()}
        record["by_shell"] = {k: v.sum(axis=(0, 1)).tolist() for k, v in counts.items()}
        record["outputs"]["membership.csv"] = sha256(output / "membership.csv")
        print(record["counts"], flush=True)
        for name in POPULATIONS:
            if not counts[name].any():
                raise ValueError(f"No {name} samples. Choose a longer interval.")
            grid = Grid(
                **geometry,
                name=f"grid_{name}",
                data_source=f"master.csv sha256={record['master_sha256']} selection={name} post_rotation_stride={sample_stride}",
                file_name=f"grid_{name}",
            )
            record["shell_centres_rm"] = grid.r.tolist()
            record["altitude_edges_km"] = (
                (np.append(grid.r_bins, grid.r[-1] + grid.dr / 2) - 1) * grid.radius_km
            ).tolist()
            grid.bin_frames(selected_frames(blocks, name))
            if not np.array_equal(np.nan_to_num(grid.measurement_counts), counts[name]):
                raise ValueError(f"{name} binned counts differ from the selected rows")
            # Missing neighbours leave some derivatives undefined in sparse cells.
            with np.errstate(invalid="ignore"):
                grid.current_densities()
                grid.currents_uncertainties()
            record["finite_current_cells"][name] = int(np.isfinite(grid.J_tot).sum())
            path = grid.save(output)
            record["outputs"][path.name] = sha256(path)
            print(f"Checked {path.name}", flush=True)
            del grid
        write_manifest(output / "manifest.json", record)
        output.rename(run / "grids")
    print(f"Wrote {run / 'grids'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=cfg.PAPER_RUN,
        help="Directory containing master.csv and master.json",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel selection processes"
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=DEFAULT_SAMPLE_STRIDE,
        help="Keep every Nth original daily record after rotation of a 1 Hz master",
    )
    parser.add_argument(
        "--radial-spacing-km",
        type=float,
        default=DEFAULT_RADIAL_SPACING_KM,
        help="Override the radial shell width in km for all five Grids",
    )
    parser.add_argument(
        "--inner-altitude-km",
        type=float,
        default=DEFAULT_INNER_ALTITUDE_KM,
        help="Set the lower edge of the first shell above the reference radius in km",
    )
    build(**vars(parser.parse_args()))
