"""Measure radial sensitivity from pairs of already filled spherical grids.

Run python -m paper.radial_sensitivity RUN_DIRECTORY to read run.json and the
named pickles. Optional --min-orbits and --altitude-km LOW HIGH change the mask.
For other grids, call analyze_pairs([(even1, odd1), (even2, odd2), ...]).

V is the volume mean of the squared vector half-difference. L is the mean
dot product between the two changes relative to the finest corresponding
half-maps, which can be negative for a finite sample. E = V + L estimates
error relative to the expected finest map for independent, balanced halves.
The seven-cell smoother and curl are both part of the resolution under test.
"""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mars_currents.grid import Grid


def _snapshot(grid, min_orbits):
    """Retain just the arrays needed for the comparison, releasing heavy cells."""
    if isinstance(grid, (str, Path)):
        grid = Grid.from_file(grid)
    field = np.stack((grid.Bsmr, grid.Bsmth, grid.Bsmphi), axis=-1)
    current = np.stack((grid.Jr, grid.Jth, grid.Jphi), axis=-1)
    supported = np.isfinite(field).all(axis=-1)
    if min_orbits:
        if not hasattr(grid, "orbit_counts"):
            raise ValueError(
                "Supply grid.orbit_counts or set min_orbits=0 for finite coverage"
            )
        supported &= grid.orbit_counts >= min_orbits

    # The curl uses six face neighbours. Longitude is periodic, unlike r and theta.
    stencil = supported & np.isfinite(current).all(axis=-1)
    for axis in range(3):
        stencil &= np.roll(supported, 1, axis) & np.roll(supported, -1, axis)
    stencil[:, [0, -1], :] = False
    stencil[:, :, [0, -1]] = False
    width = grid.dr * grid.radius_km
    centers = (grid.r - 1) * grid.radius_km
    edges = np.append(centers - width / 2, centers[-1] + width / 2)
    limits = getattr(grid, "altitude_limits_km", (edges[0], edges[-1]))
    return dict(
        width=width,
        edges=edges,
        limits=limits,
        radius=grid.radius_km,
        th=grid.th,
        phi=grid.phi,
        dth=grid.dth,
        dphi=grid.dphi,
        B=field,
        J=current,
        ratio=grid.divB_curlB,
        supported=supported,
        stencil=stencil,
    )


def _aligned_pairs(pairs, min_orbits, altitude_km):
    """Split the common radial range at *all* bin edges to integrate exact overlaps."""
    snapshots = []
    for even, odd in pairs:
        a = _snapshot(even, min_orbits)
        b = _snapshot(odd, min_orbits)
        if isinstance(even, (str, Path)):
            gc.collect()
        if not np.array_equal(a["edges"], b["edges"]):
            raise ValueError("Both halves must have the same radial bins")
        snapshots.append((a, b))
    snapshots.sort(key=lambda pair: pair[0]["width"])
    if len({a["width"] for a, _ in snapshots}) != len(snapshots) or len(snapshots) < 2:
        raise ValueError("Expected at least two pairs with distinct radial spacings")
    reference = snapshots[0][0]
    lower, upper = altitude_km if altitude_km is not None else (-np.inf, np.inf)
    for pair in snapshots:
        for grid in pair:
            for key in ("radius", "th", "phi", "dth", "dphi"):
                if not np.array_equal(grid[key], reference[key]):
                    raise ValueError(f"Incompatible grids for {key}")
            lower = max(lower, grid["limits"][0], grid["edges"][0])
            upper = min(upper, grid["limits"][1], grid["edges"][-1])
    if lower >= upper:
        raise ValueError("No shared radial interval")
    edges = np.unique(np.concatenate([a["edges"] for a, _ in snapshots]).round(8))
    edges = np.r_[lower, edges[(edges > lower + 1e-8) & (edges < upper - 1e-8)], upper]
    midpoints = (edges[:-1] + edges[1:]) / 2
    # Solid angle is proportional to sin(theta) for equal angular steps.
    volumes = np.sin(reference["th"])[None, :, None] * np.diff(
        (edges + reference["radius"]) ** 3
    )
    weights = np.broadcast_to(volumes, (len(reference["phi"]), *volumes.shape[1:]))
    for a, b in snapshots:
        indices = np.searchsorted(a["edges"], midpoints) - 1
        for grid in (a, b):
            for key in ("supported", "stencil", "B", "J", "ratio"):
                grid[key] = grid[key][:, :, indices]
    return snapshots, weights, edges


def _errors(even, odd, ref_even, ref_odd, weights):
    """Variance of the half-sum and cross-validated squared change from the finest grid."""
    variance = np.average(np.sum((even - odd) ** 2, axis=-1), weights=weights) / 4
    change = np.sum((even - ref_even) * (odd - ref_odd), axis=-1)
    loss = np.average(change, weights=weights)
    return variance, loss, variance + loss


def analyze_pairs(pairs, *, min_orbits=0, altitude_km=None):
    """Accept an iterable of (even, odd) Grid instances or saved paths, in any order.

    Each pair should use disjoint orbits and the same smoothing as all other
    pairs. Without orbit counts, leave min_orbits at zero for finite stencils.
    The reference is the finest supplied pair. Errors are squared vector norms.
    """
    if min_orbits < 0:
        raise ValueError("min_orbits must be nonnegative")
    aligned, weights, edges = _aligned_pairs(pairs, min_orbits, altitude_km)
    common = np.logical_and.reduce([a["stencil"] & b["stencil"] for a, b in aligned])
    if not common.any():
        raise ValueError("No shared cells with adequate stencil support")
    w = weights[common]
    ref_a, ref_b = aligned[0]
    radial = np.flatnonzero(common.any(axis=(0, 1)))
    rows = []
    for a, b in aligned:
        row = dict(
            width_km=a["width"],
            dtheta_deg=np.rad2deg(a["dth"]),
            dphi_deg=np.rad2deg(a["dphi"]),
            min_orbits=min_orbits,
            lower_km=edges[0],
            upper_km=edges[-1],
            shared_lower_km=edges[radial[0]],
            shared_upper_km=edges[radial[-1] + 1],
            centers_pct=100
            * np.average(a["supported"] & b["supported"], weights=weights),
            stencil_pct=100 * np.average(a["stencil"] & b["stencil"], weights=weights),
            shared_pct=100 * w.sum() / weights.sum(),
        )
        for field in ("B", "J"):
            variance, loss, total = _errors(
                a[field][common],
                b[field][common],
                ref_a[field][common],
                ref_b[field][common],
                w,
            )
            row.update(
                {f"{field}_V": variance, f"{field}_L": loss, f"{field}_E": total}
            )

        # Pool the two half-map distributions with equal weight. Exclude 0/0.
        ratios = np.concatenate([a["ratio"][common], b["ratio"][common]])
        defined = ~np.isnan(ratios)
        if not defined.any():
            row["div_curl_median"] = np.nan
        else:
            row["div_curl_median"] = float(
                np.quantile(
                    ratios[defined],
                    0.5,
                    weights=np.tile(w, 2)[defined],
                    method="inverted_cdf",
                )
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_sensitivity(results, output):
    """Draw the four diagnostics with the same physical spacing axis."""
    x = results.width_km.to_numpy()
    first = results.iloc[0]
    navy, blue, orange, teal = "#162e46", "#2666aa", "#bd561b", "#14796e"
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=True)
    fig.subplots_adjust(
        left=0.085, bottom=0.155, right=0.97, top=0.852, wspace=0.23, hspace=0.35
    )
    fig.text(
        0.055,
        0.949,
        "Radial resolution of MAVEN magnetic fields and currents",
        fontsize=21,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.055,
        0.905,
        f"Even and odd orbits   /   {first.lower_km:,.1f}–{first.upper_km:,.1f} km altitude   /   "
        f"{first.dtheta_deg:g}° colatitude × {first.dphi_deg:g}° longitude   /   {x[0]:g} km reference",
        fontsize=12,
        color="#42576b",
    )
    for axis, title in zip(
        axes.flat,
        [
            "a   Coverage in both halves",
            "b   Smoothed magnetic field",
            "c   Current density",
            "d   Magnetic divergence relative to curl",
        ],
    ):
        axis.set_title(
            title, fontsize=14, loc="left", weight="bold", color=navy, pad=12
        )
        axis.set_xticks(x, labels=[f"{v:g}" for v in x])
        axis.tick_params(labelsize=10, colors=navy, length=3)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce4ec", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9babb9")
        axis.margins(x=0.04, y=0.12)
    coverage, field, current, divergence = axes.flat
    coverage.plot(x, results.centers_pct, "o-", color=blue, label="Cell center")
    coverage.plot(x, results.stencil_pct, "s-", color=teal, label="Full curl stencil")
    coverage.axhline(
        first.shared_pct,
        color=navy,
        ls="--",
        label=f"Shared by all widths ({first.shared_pct:.1f}%)",
    )
    coverage.set_ylabel("Fraction of volume (%)")
    coverage.set_ylim(min(first.shared_pct - 8, 80), 101)
    coverage.legend(frameon=False, loc="lower right", fontsize=10)
    for axis, key, unit in [(field, "B", "nT²"), (current, "J", "(nA/m²)²")]:
        axis.plot(
            x,
            results[f"{key}_V"],
            "o--",
            ms=5,
            lw=1.7,
            color=blue,
            label="Sampling variance",
        )
        axis.plot(
            x,
            results[f"{key}_L"],
            "s--",
            ms=5,
            lw=1.7,
            color=orange,
            label="Lost structure",
        )
        axis.plot(x, results[f"{key}_E"], "o-", lw=2.3, ms=5, color=navy, label="Total")
        axis.set_ylabel(f"Estimated squared error  [{unit}]")
        axis.legend(frameon=False, fontsize=10, loc="best" if key == "B" else "upper right")
    # Show the low-error end of the curve when a noisy fine grid dominates.
    # Cross-validated estimates can be negative, so use a fraction of the
    # plotted range instead of a percentage of the minimum.
    near_min = results.J_E <= results.J_E.min() + 0.05 * np.ptp(results.J_E)
    tail = results.loc[near_min.idxmax() :]
    if len(tail) >= 3 and np.ptp(results.J_E) > 2 * np.ptp(tail.J_E):
        zoom = current.inset_axes([0.245, 0.49, 0.40, 0.36])
        zoom.plot(tail.width_km, tail.J_E, "o-", color=navy, lw=1.6, ms=4)
        if tail.J_E.min() < 0 < tail.J_E.max():
            zoom.axhline(0, color="#758594", linewidth=1, zorder=1)
        best = tail.loc[tail.J_E.idxmin()]
        zoom.scatter(
            best.width_km, best.J_E, s=60, edgecolors=teal, facecolors="none", zorder=3
        )
        zoom.set_title("Total near minimum", fontsize=10, color=navy)
        zoom.set_xticks(tail.width_km, labels=[f"{v:g}" for v in tail.width_km])
        zoom.margins(x=0.07, y=0.2)
        zoom.tick_params(labelsize=8, length=2, colors=navy)
        zoom.grid(axis="y", color="#dce4ec", linewidth=0.7)
        zoom.spines[:].set_color("#9babb9")
    divergence.plot(x, results.div_curl_median, "o-", color=teal, lw=2)
    divergence.set_ylabel(
        r"Median $|\nabla\,\cdot\,\mathbf{B}|\,/\,|\nabla\,\times\,\mathbf{B}|$"
    )
    for axis in axes[1]:
        axis.set_xlabel("Radial bin width (km)", labelpad=6)
    support = (
        f"≥ {int(first.min_orbits)} distinct orbits per cell per half"
        if first.min_orbits
        else "finite field values in both halves"
    )
    fig.text(
        0.055,
        0.062,
        f"Coverage requires {support}. Panels b–d use the shared volume with all six curl neighbours supported.",
        fontsize=10.5,
        color="#42576b",
    )
    fig.text(
        0.055,
        0.033,
        f"Shared volume spans {first.shared_lower_km:,.1f}–{first.shared_upper_km:,.1f} km. "
        "All panels use volume weights. Panel d pools the two halves.",
        fontsize=10.5,
        color="#42576b",
    )
    fig.savefig(output / "sensitivity.png", dpi=180)
    plt.close(fig)


def analyze_run(directory, *, min_orbits=5, altitude_km=None):
    """Reanalyze the saved pairs listed in a run manifest, without MAG input."""
    directory = Path(directory)
    manifest = json.loads((directory / "run.json").read_text())
    pairs = [(directory / p["even"], directory / p["odd"]) for p in manifest["pairs"]]
    results = analyze_pairs(pairs, min_orbits=min_orbits, altitude_km=altitude_km)
    output = Path(tempfile.mkdtemp(prefix="analysis-", dir=directory))
    results.to_csv(output / "sensitivity.csv", index=False)
    plot_sensitivity(results, output)
    print(results.to_string(index=False))
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--min-orbits", type=int, default=5)
    parser.add_argument("--altitude-km", type=float, nargs=2, metavar=("LOW", "HIGH"))
    args = parser.parse_args()
    analyze_run(
        args.directory, min_orbits=args.min_orbits, altitude_km=args.altitude_km
    )
