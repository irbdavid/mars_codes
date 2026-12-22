"""Cross-predict 25 km maps from independent orbit halves.

Run with python -m paper.radial_cross_validation RUN_DIRECTORY.
The input is the manifest and saved grids from build_radial_grids.py.
"""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mars_currents.grid import Grid
from mars_currents.maps import single_mollweide_map
from paper.radial_sensitivity import _snapshot

FIELDS = ("raw_B", "B", "J")
WIDTHS = (12.5, 25, 50, 75, 100, 125, 150)
TARGET = 25


def project(grid, heights):
    """Interpolate along each radial column, requiring supported endpoints."""
    source = np.round((grid.r - 1) * grid.radius_km, 8)
    right = np.searchsorted(source, heights)
    if heights[0] < source[0] or heights[-1] > source[-1]:
        raise ValueError("Prediction would require radial extrapolation")
    left = np.where(source[right] == heights, right, right - 1)
    distance = source[right] - source[left]
    fraction = np.divide(
        heights - source[left], distance, out=np.zeros_like(heights), where=distance > 0
    )
    data = _snapshot(grid, min_orbits=5)
    data["raw_B"] = np.stack((grid.Br, grid.Bth, grid.Bphi), axis=-1)
    valid = data["stencil"][:, :, left] & data["stencil"][:, :, right]
    result = {}
    for key in FIELDS:
        values = data[key]
        result[key] = (1 - fraction[:, None]) * values[:, :, left] + fraction[
            :, None
        ] * values[:, :, right]
        valid &= np.isfinite(result[key]).all(axis=-1)
    return valid, result


def compare(directory, *, map_output=None, widths=WIDTHS):
    manifest = json.loads((directory / "run.json").read_text())
    paths = {p["width_km"]: p for p in manifest["pairs"]}
    target = Grid.from_file(directory / paths[TARGET]["even"])
    radius = target.radius_km
    centers = np.round((target.r - 1) * radius, 8)
    heights = centers[(centers >= 150) & (centers <= 1500)]
    common = np.ones((*target.shape[:2], len(heights)), dtype=bool)
    maps = {}
    for width in widths:
        for half in ("even", "odd"):
            grid = (
                target
                if (width, half) == (TARGET, "even")
                else Grid.from_file(directory / paths[width][half])
            )
            if not (
                np.array_equal(grid.th, target.th)
                and np.array_equal(grid.phi, target.phi)
                and grid.radius_km == radius
                and np.isclose(grid.dr * radius, width)
                and grid.orbit_parity == half
            ):
                raise ValueError(f"Incompatible grid at {width} km, {half}")
            valid, maps[width, half] = project(grid, heights)
            common &= valid
            del grid

    if map_output is not None:
        plot_currents(target, heights, maps, common, map_output)
    return score(target, heights, maps, common, widths)


def score(target, heights, maps, common, widths):
    """Evaluate the selected radial widths over their shared volume."""
    radius = target.radius_km
    first = heights[common.any(axis=(0, 1))][0] - TARGET / 2
    bands = [(first, 1500), (first, 500), (500, 1000), (1000, 1500)]
    rows = []
    for low, high in bands:
        # Count only the volume of each target cell inside the band.
        bounds = np.clip(heights[:, None] + np.array([-0.5, 0.5]) * TARGET, low, high)
        volumes = np.diff((bounds + radius) ** 3, axis=1).ravel()
        weights = common * np.sin(target.th)[None, :, None] * volumes
        keep = weights > 0
        if not keep.any():
            raise ValueError(f"No supported predictions in {low}–{high} km")
        for width in widths:
            row = dict(
                low_km=low,
                high_km=high,
                width_km=width,
                target_cells=keep.sum(),
                weight=weights.sum(),
                coverage_pct=100
                * weights.sum()
                / (len(target.phi) * np.sin(target.th).sum() * volumes.sum()),
            )
            for key in FIELDS:
                errors = []
                for train, test in (("even", "odd"), ("odd", "even")):
                    diff = maps[width, train][key][keep] - maps[TARGET, test][key][keep]
                    mse = np.average(diff**2, weights=weights[keep], axis=0)
                    errors.append(mse)
                    row[f"{key}_horizontal_from_{train}"] = np.sqrt(mse[1:].sum())
                pooled = np.mean(errors, axis=0)
                for component, value in zip(("r", "theta", "phi"), pooled):
                    row[f"{key}_{component}"] = np.sqrt(value)
                row[f"{key}_horizontal"] = np.sqrt(pooled[1:].sum())
                row[f"{key}_vector"] = np.sqrt(pooled.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def save_figure(fig, output, stem):
    for extension in ("pdf", "png"):
        fig.savefig(
            output / f"{stem}.{extension}",
            bbox_inches="tight",
            pad_inches=0.04,
            dpi=220,
        )
    plt.close(fig)


def plot(df, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.subplots_adjust(bottom=0.27, wspace=0.3)
    labels = (r"$B_h$ (raw)", r"$B_h$ (smoothed)", r"$J_h$")
    for i, (ax, key, label) in enumerate(zip(axes, FIELDS, labels)):
        bands = df.groupby(["low_km", "high_km"], sort=False)
        for ((lo, hi), group), style, color in zip(
            bands, ("o-", "s--", "^-.", "D:"), ("k", "C0", "C1", "C2")
        ):
            ax.plot(
                group.width_km,
                group[key + "_horizontal"],
                style,
                color=color,
                ms=5,
                label=rf"{lo:.0f}–{hi:.0f} km",
            )
        ax.set_title(label, fontsize=14)
        ax.set_title(f"{chr(97 + i)})", loc="left", fontsize=14)
        widths = df.width_km.unique()
        ax.set_xticks(widths, [f"{d:g}" for d in widths])
        if widths[0] == 12.5:
            ax.get_xticklabels()[0].set_ha("right")
        ax.set_xlabel(r"$\Delta r$ [km]", fontsize=14)
        unit = r"nA/m$^2$" if key == "J" else "nT"
        ax.set_ylabel(f"RMSE [{unit}]", fontsize=14)
        ax.margins(x=0.06, y=0.1)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0),
        ncol=4,
        frameon=False,
        fontsize=12,
    )
    save_figure(fig, output, "cross-validation")


def plot_currents(target, heights, maps, common, output):
    """Show the horizontal direction and signed J_phi on shared target cells."""
    fig, axes = plt.subplots(
        6, 3, figsize=(15, 16), subplot_kw={"projection": "mollweide"}
    )
    fig.subplots_adjust(wspace=0.08, hspace=0.14, right=0.9)
    for band, (altitude, limit) in enumerate(((400, 35), (750, 16), (1250, 10))):
        k = np.argmin(abs(heights - altitude))
        for parity, half in enumerate(("even", "odd")):
            row = 2 * band + parity
            for col, width in enumerate((25, 50, 75)):
                ax = axes[row, col]
                current = maps[width, half]["J"][:, :, k]
                theta = np.where(common[:, :, k], current[..., 1], np.nan)
                phi = np.where(common[:, :, k], current[..., 2], np.nan)
                magnitude = np.hypot(theta, phi)
                magnitude[magnitude == 0] = np.nan
                single_mollweide_map(
                    target,
                    phi,
                    ir=0,
                    ax=ax,
                    arrows=(phi / magnitude, theta / magnitude),
                    title=rf"$\Delta r = {width}\,\mathrm{{km}}$" if row == 0 else "",
                    vmin=-limit,
                    vmax=limit,
                    cmap="RdBu_r",
                    show_radius=False,
                    note_medians=None,
                    add_colorbar=False,
                    fts=14,
                    quiver_kwargs=dict(
                        pivot="middle",
                        scale=24,
                        width=0.004,
                        edgecolor="white",
                        linewidth=0.15,
                    ),
                )
                ax.annotate(
                    f"{chr(97 + col)}{row + 1}",
                    (0.02, 0.98),
                    xycoords="axes fraction",
                    va="top",
                    size="large",
                )
                if row < len(axes) - 1:
                    ax.set_xlabel("")
                    ax.tick_params(axis="x", labelbottom=False)
                if col:
                    ax.set_ylabel("")
                    ax.tick_params(axis="y", labelleft=False)
                else:
                    ax.annotate(
                        half.capitalize(), (0, 0), xycoords="axes fraction", fontsize=12
                    )
        pair = axes[2 * band : 2 * band + 2]
        bounds = [a.get_position() for a in pair[:, 0]]
        mid = (bounds[0].y1 + bounds[1].y0) / 2
        fig.text(
            0.048,
            mid,
            rf"$h = {heights[k]:.1f}\,\mathrm{{km}}$",
            rotation=90,
            ha="center",
            va="center",
            fontsize=14,
        )
        cax = fig.add_axes([0.915, mid - 0.092, 0.009, 0.184])
        bar = fig.colorbar(
            pair[0, 0]._mars_currents_cmesh,
            cax=cax,
            extend="both",
            ticks=np.linspace(-limit, limit, 5),
        )
        bar.set_label(r"$J_\phi$ [nA/m$^2$]", fontsize=14)
    save_figure(fig, output, "horizontal-current-maps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--exclude-12.5",
        dest="exclude_finest",
        action="store_true",
        help="Recompute shared coverage and errors for 25–150 km only.",
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Redraw the curves from cross-validation.csv in the supplied directory.",
    )
    args = parser.parse_args()
    if args.cached:
        if args.exclude_finest:
            parser.error("Changing shared coverage requires the paired Grids")
        df = pd.read_csv(args.directory / "cross-validation.csv")
        output = Path(tempfile.mkdtemp(prefix="curves-", dir=args.directory))
        plot(df, output)
        print(output)
        raise SystemExit
    widths = WIDTHS[1:] if args.exclude_finest else WIDTHS
    prefix = (
        "cross-validation-25-to-150km-"
        if args.exclude_finest
        else "cross-validation-25km-"
    )
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=args.directory))
    df = compare(args.directory, map_output=output, widths=widths)
    df.to_csv(output / "cross-validation.csv", index=False)
    plot(df, output)
    print(output)
    print(
        df[
            [
                "low_km",
                "high_km",
                "width_km",
                "B_horizontal",
                "J_horizontal",
                "J_horizontal_from_even",
                "J_horizontal_from_odd",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
