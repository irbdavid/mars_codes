"""Prepare one time-ordered MAG record for all paper selections."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import spiceypy as spice

from mars_currents import config as cfg
from mars_currents import mag_files, mse_processing as mse

if __package__:
    from .run_files import sha256, write_manifest
else:  # Running the file directly from an editor
    from run_files import sha256, write_manifest

START = date(2014, 10, 11)
END = date(2020, 8, 14)  # inclusive UTC day
DEFAULT_STRIDE = 1
RADIUS_KM = 3396.0
ABERRATION_DEG = 4
RAW = ["time", "Bx", "By", "Bz", "X", "Y", "Z"]
MSE = [
    "Bx_mse",
    "By_mse",
    "Bz_mse",
    "X_mse",
    "Y_mse",
    "Z_mse",
    "R_mse",
    "th_mse",
    "phi_mse",
]


def geographic_z(frame):
    """Project uncorrected MSO positions onto the geographic north pole."""
    poles = np.array([spice.pxform("MAVEN_MSO", "IAU_MARS", t)[2] for t in frame.time])
    return np.einsum("ij,ij->i", poles, frame[["X", "Y", "Z"]].to_numpy())


def read_blocks(paths, stride, inputs, days=10):
    """Retain the source file number and zero-based data record before sorting."""
    for start in range(0, len(paths), days):
        frames = []
        for number, path in enumerate(paths[start : start + days], start):
            day = pd.DataFrame(mag_files.read_mag_day(path, stride), columns=RAW)
            day["file_id"] = number
            day["row"] = np.arange(len(day)) * stride
            inputs.append(
                dict(file_id=number, path=path, sha256=sha256(path), sampled=len(day))
            )
            frames.append(day)
        block = pd.concat(frames, ignore_index=True)
        block[["X", "Y", "Z"]] /= RADIUS_KM
        mse.apply_aberration(block, ABERRATION_DEG)
        yield block


def complete_passes(blocks, first, stop, longest_orbit=np.inf):
    """Split only at outbound crossings so each upstream pass stays intact.

    Keep the next outbound sample as look-ahead for clock assignment. Write
    that sample once, with its own pass. Hold back the final day for possible
    time overlaps between daily files.
    """
    pending = pd.DataFrame()
    for block in blocks:
        block = block.loc[(block.time >= first) & (block.time < stop)]
        pending = pd.concat([pending, block], ignore_index=True)
        if pending.empty:
            continue
        pending = pending.sort_values("time", kind="stable", ignore_index=True)
        pending, outbound, _ = mse.crossings(pending)
        safe = [
            i for i in outbound if pending.time.iat[i] < pending.time.iat[-1] - 86400
        ]
        if safe:
            cut = safe[-1]
            yield pending.iloc[: cut + 1].copy(), cut
            pending = pending.iloc[cut:].copy()
        else:
            # MAVEN can stay inside the shock for months. Once an entire
            # orbit has elapsed, no later crossing can supply a clock angle
            # for this gap. Release the old rows and retain one day of overlap.
            # Keep accumulated row counts JSON-serializable on long gaps.
            cut = int(pending.time.searchsorted(pending.time.iat[-1] - 86400))
            upstream = np.flatnonzero(pending["loc"])
            inbound = upstream[-1] + 1 if upstream.size else 0
            if (
                cut > inbound
                and pending.time.iat[cut] - pending.time.iat[inbound] > longest_orbit
            ):
                yield pending.iloc[:cut].copy(), cut
                pending = pending.iloc[cut:].copy()
    if not pending.empty:
        yield pending.reset_index(drop=True), len(pending)


def rotate(frame, orbits, window, count):
    """Use all crossings to determine the rotation, then discard look-ahead."""
    frame, rejected = mse.assign_clock_angles(
        frame, orbits, window, *mse.find_cross_idx(frame)
    )
    frame, _ = mse.rotated_to_mse(
        df=frame, remove=rejected, smooth_factor=window, save=(False, "")
    )
    result = frame.iloc[:count][
        ["file_id", "row", *RAW, "loc", "clock_angle", *MSE]
    ].copy()
    result["Z_iau_mars"] = geographic_z(result)
    result["valid_mse"] = np.isfinite(result[["clock_angle", *MSE]]).all(axis=1)
    return result


def write_passes(path, frame, orbits, window, count):
    """Rotate a complete group of passes and return a small summary."""
    result = rotate(frame, orbits, window, count)
    result.to_csv(path, index=False, header=path.name == "0.csv")
    return (
        path,
        count,
        int(result.valid_mse.sum()),
        int((result.time.diff() == 0).sum()),
        float(result.time.iat[0]),
        float(result.time.iat[-1]),
    )


def ordered_parts(passes, orbits, window, workers, kernel, directory):
    """Use separate SPICE processes and collect their CSV parts in time order."""
    if workers == 1:
        for i, (frame, count) in enumerate(passes):
            yield write_passes(directory / f"{i}.csv", frame, orbits, window, count)
        return

    # Bound the number of frames held in memory even on a full mission run.
    jobs = deque()
    with ProcessPoolExecutor(
        workers, initializer=spice.furnsh, initargs=(str(kernel),)
    ) as pool:
        for i, (frame, count) in enumerate(passes):
            path = directory / f"{i}.csv"
            jobs.append(pool.submit(write_passes, path, frame, orbits, window, count))
            if len(jobs) >= workers + 2:
                yield jobs.popleft().result()
        while jobs:
            yield jobs.popleft().result()


def build(
    run, start=START, end=END, stride=DEFAULT_STRIDE, median_seconds=300, workers=1
):
    if workers < 1:
        raise ValueError("Choose at least one worker")
    if start > end or stride < 1 or median_seconds < stride:
        raise ValueError("Check date order, positive stride and median duration")
    window = round(median_seconds / stride)
    kernel = cfg.KERNELS / "maven_time_frames.tm"
    orbit_file = cfg.DATA / "maven_orbits.txt"
    spice.furnsh(str(kernel))
    orbits = pd.read_csv(orbit_file, sep=", ", header=2, engine="python")
    first = spice.utc2et(f"{start}T00:00:00")
    stop = spice.utc2et(f"{end + timedelta(days=1)}T00:00:00")
    paths, missing = mag_files.create_paths(
        f"{start}T00:00:00",
        f"{end}T00:00:00",
        "ss",
        "1s",
        cfg.MAG_DATA / "mag_ss1s/l2",
        verbose=False,
    )
    if not paths:
        raise FileNotFoundError("No MAG files in the requested interval")
    kernels = [spice.kdata(i, "ALL")[0] for i in range(spice.ktotal("ALL"))]
    record = dict(
        start_utc=str(start),
        end_utc_inclusive=str(end),
        stride=stride,
        workers=workers,
        median_seconds_requested=median_seconds,
        median_samples=window,
        radius_km=RADIUS_KM,
        aberration_deg=ABERRATION_DEG,
        bow_shock=mse.BOW_SHOCK_PARAMETERS,
        auxiliary_sha256={str(p): sha256(p) for p in [orbit_file, *kernels]},
        missing_files=missing,
        files=[],
    )
    run.mkdir(parents=True, exist_ok=False)
    partial = run / "master.csv.partial"
    total = valid = ties = 0
    previous = -np.inf
    blocks = read_blocks(paths, stride, record["files"], days=3 if stride == 1 else 10)
    passes = complete_passes(blocks, first, stop, np.diff(orbits.PERIAPSIS_ET).max())
    print(
        f"{len(paths)} files, {len(missing)} missing days, stride {stride}, median {window} samples"
    )
    with TemporaryDirectory(dir=run) as tmp, partial.open("xb") as stream:
        parts = ordered_parts(passes, orbits, window, workers, kernel, Path(tmp))
        for path, count, usable, repeats, begin, last in parts:
            if begin < previous:
                raise ValueError("Time reversal across processing blocks")
            if not total:
                record["first_et"] = begin
            with path.open("rb") as part:
                copyfileobj(part, stream)
            path.unlink()
            ties += repeats + int(begin == previous)
            previous = last
            total += count
            valid += usable
            print(
                f"{total:,} rows through {spice.et2utc(previous, 'ISOC', 0)}",
                flush=True,
            )
    if not valid:
        raise ValueError(
            "No usable MSE samples. Check the interval and orbit coverage."
        )
    master = partial.rename(run / "master.csv")
    record.update(
        rows=total,
        valid_mse=valid,
        last_et=previous,
        equal_time_steps=ties,
        master_sha256=sha256(master),
    )
    write_manifest(run / "master.json", record)
    print(f"Wrote {master} with {valid:,} valid MSE samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=cfg.PAPER_RUN, help="New output directory"
    )
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument(
        "--end", type=date.fromisoformat, default=END, help="Inclusive UTC date"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help="Keep every Nth record per day, 1 for native cadence",
    )
    parser.add_argument("--median-seconds", type=int, default=300)
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel rotation processes"
    )
    build(**vars(parser.parse_args()))
