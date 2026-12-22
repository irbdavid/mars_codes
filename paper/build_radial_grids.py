"""Generate paired MAVEN grids, then run the radial sensitivity analysis.

Run from the repository root with MARS_CURRENTS_DATA_ROOT set to the data
directory, e.g. python -m paper.build_radial_grids --widths 12.5 25 50 100.
Omit --widths for the eight-width study. All widths use the original 10 degree
colatitude and 18 degree azimuth bins. Each run has its own output directory.
"""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from mars_currents import config
from mars_currents.grid import Grid

if __package__:
    from .radial_sensitivity import analyze_run
else:
    from radial_sensitivity import analyze_run

WIDTHS_KM = (12.5, 25, 50, 75, 100, 125, 150, 200)
RADIUS_KM = 3396.0
DTH_DEG, DPHI_DEG = 10, 18
ALTITUDE_KM = (84.9, 6484.9)
MAG_FILE = "mag_mse_2014-10-20_2020-08-13_n20_all.csv"
POSITION = ["phi_mse", "th_mse", "R_mse"]
COLUMNS = ["Bx_mse", "By_mse", "Bz_mse", "X_mse", "Y_mse", "Z_mse", *POSITION]


def split_orbits(source, orbit_file, directory, sample_stride=1):
    """Match ETs to [START_ET, FINISH_ET) and exclude gaps in the orbit file."""
    table = pd.read_csv(orbit_file, comment="#", skipinitialspace=True)
    starts = table.START_ET.to_numpy()
    ends = table.FINISH_ET.to_numpy()
    numbers = table.ORBIT_NUMBER.to_numpy()
    if not (np.all(starts < ends) and np.all(ends[:-1] <= starts[1:])):
        raise ValueError("Invalid or overlapping orbit intervals")
    bounds = 1 + np.array(ALTITUDE_KM) / RADIUS_KM
    columns = ["time", *COLUMNS]
    master = "valid_mse" in pd.read_csv(source, nrows=0).columns
    if master:
        columns.append("valid_mse")
    if sample_stride != 1:
        if sample_stride < 1 or not master:
            raise ValueError(
                "Post-rotation sampling requires a positive stride and an MSE master"
            )
        metadata = json.loads(source.with_name("master.json").read_text())
        if metadata["stride"] != 1:
            raise ValueError("Post-rotation sampling requires a stride-1 master")
        columns.append("row")
    stats = dict(in_range=0, unmatched=0, invalid_vectors=0)
    for i, frame in enumerate(pd.read_csv(source, usecols=columns, chunksize=250_000)):
        if master:
            frame = frame.loc[frame.valid_mse.eq(True)]
        if sample_stride != 1:
            frame = frame.loc[frame["row"] % sample_stride == 0]
        frame = frame.loc[frame.R_mse.between(*bounds, inclusive="right")].copy()
        stats["in_range"] += len(frame)
        times = frame.time.to_numpy()
        indices = np.searchsorted(starts, times, side="right") - 1
        matched = (indices >= 0) & (times < ends[indices])
        valid = np.isfinite(frame[COLUMNS]).all(axis=1).to_numpy()
        stats["unmatched"] += int((~matched).sum())
        stats["invalid_vectors"] += int((matched & ~valid).sum())
        frame["orbit"] = numbers[indices]
        for parity, label in enumerate(("even", "odd")):
            select = matched & valid & (frame.orbit.to_numpy() % 2 == parity)
            frame.loc[select, [*COLUMNS, "orbit"]].to_csv(
                directory / f"{label}.csv", mode="a", index=False, header=i == 0
            )
    return stats


def orbit_counts(grid, samples):
    """Count distinct orbits using the same right-closed bins as Grid.bin_data."""
    edges = (grid.phi_bins, grid.th_bins, grid.r_bins)
    indices = [
        np.digitize(samples[col], bins, right=True) - 1
        for col, bins in zip(POSITION, edges)
    ]
    cells = np.ravel_multi_index(indices, grid.shape)
    counts = np.bincount(cells, minlength=np.prod(grid.shape)).reshape(grid.shape)
    if not np.array_equal(counts, np.nan_to_num(grid.measurement_counts)):
        raise ValueError("Orbit assignment disagrees with Grid measurement counts")
    unique = pd.DataFrame({"cell": cells, "orbit": samples.orbit}).drop_duplicates()
    return np.bincount(unique.cell, minlength=counts.size).reshape(grid.shape)


def build_grid(width, label, source, samples, directory):
    dr = width / RADIUS_KM
    start, stop = ALTITUDE_KM
    bins = int(np.ceil((stop - start) / width))
    first = 1 + start / RADIUS_KM + dr / 2
    # Grid creates one lower edge per center. Include one empty outer center
    # to close the last populated bin, even for a non-integral radial span.
    grid = Grid(
        dr=dr,
        radius_km=RADIUS_KM,
        r_lim=(first, first + (bins - 0.5) * dr),
        dth_deg=DTH_DEG,
        dphi_deg=DPHI_DEG,
        name=f"{label}_{width:g}km",
        data_source=label,
    )
    if len(grid.r_bins) != bins + 1:
        raise ValueError("Unexpected number of radial edges")
    grid.bin_data(source)
    grid.orbit_counts = orbit_counts(grid, samples)
    grid.orbit_parity = label
    grid.altitude_limits_km = ALTITUDE_KM
    if grid.orbit_counts[..., -1].any():
        raise ValueError("Unexpected observations in the outer guard cell")
    with np.errstate(invalid="ignore", divide="ignore"):
        grid.current_densities(smoothed=True)
        grid.currents_uncertainties()
    grid.calculate_JxB()
    grid.calculate_JdotE()
    return grid.save(directory)


def generate(source, orbit_file, widths, directory, sample_stride=1):
    manifest = {
        "input": str(source.resolve()),
        "sample_stride": sample_stride,
        "orbit_file": str(orbit_file.resolve()),
        "altitude_km": ALTITUDE_KM,
        "radius_km": RADIUS_KM,
        "angles_deg": [DTH_DEG, DPHI_DEG],
        "smoothed": True,
        "pairs": [{"width_km": width} for width in widths],
    }
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        manifest["selection"] = split_orbits(
            source, orbit_file, Path(tmp), sample_stride
        )
        print(manifest["selection"], flush=True)
        for label in ("even", "odd"):
            selected = Path(tmp) / f"{label}.csv"
            samples = pd.read_csv(selected, usecols=[*POSITION, "orbit"])
            manifest[label] = dict(samples=len(samples), orbits=samples.orbit.nunique())
            print(label, manifest[label], flush=True)
            for pair in manifest["pairs"]:
                path = build_grid(pair["width_km"], label, selected, samples, directory)
                pair[label] = path.name
                print(f"Saved {path.name}", flush=True)
                gc.collect()
                (directory / "run.json").write_text(
                    json.dumps(manifest, indent=2) + "\n"
                )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = (
        config.PAPER_RUN / "master.csv"
        if hasattr(config, "PAPER_RUN")
        else config.DATA / MAG_FILE
    )
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="Keep every Nth original daily row of a stride-1 master after rotation.",
    )
    parser.add_argument("--orbits", type=Path, default=config.DATA / "maven_orbits.txt")
    parser.add_argument(
        "--output-root", type=Path, default=config.RESULTS / "grid_runs"
    )
    parser.add_argument("--widths", type=float, nargs="+", default=WIDTHS_KM)
    args = parser.parse_args()
    widths = sorted(set(args.widths))
    if len(widths) < 2 or not all(np.isfinite(w) and w > 0 for w in widths):
        parser.error("Provide at least two distinct positive finite widths in km")
    args.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="radial-even-odd-", dir=args.output_root))
    print(directory, flush=True)
    generate(args.input, args.orbits, widths, directory, args.sample_stride)
    analyze_run(directory)


if __name__ == "__main__":
    main()
