"""Plot paired raw and smoothed divergence/curl maps from saved Grids."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np

from mars_currents.grid import Grid
from mars_currents.maps import single_mollweide_map


def plot(grids, output, heights=(200, 325, 450, 750, 1000, 1250, 1500)):
    """Select the nearest native radial centre, without resampling the ratios."""
    n = len(grids)
    fig, axes = plt.subplots(
        len(heights),
        2 * n,
        figsize=(8 * n, 2.25 * len(heights) + 1),
        subplot_kw={"projection": "mollweide"},
    )
    fig.subplots_adjust(
        left=0.1 / n, right=0.99, top=0.95, bottom=0.09, wspace=0.12, hspace=0.17
    )
    for i, g in enumerate(grids):
        h = (g.r - 1) * g.radius_km
        width = g.dr * g.radius_km
        pair = axes[:, 2 * i : 2 * i + 2]
        x = (pair[0, 0].get_position().x0 + pair[0, 1].get_position().x1) / 2
        fig.text(
            x,
            0.982,
            rf"$\Delta r={width:g}$ km, $\Delta\theta={g.dth_deg:g}^\circ$, $\Delta\phi={g.dphi_deg:g}^\circ$",
            ha="center",
            fontsize=14,
        )
        for row, height in enumerate(heights):
            k = np.argmin(abs(h - height))
            for col, (name, title) in enumerate(
                (("divB_curlB_raw", "Raw"), ("divB_curlB", "Smoothed"))
            ):
                ax = pair[row, col]
                single_mollweide_map(
                    g,
                    name,
                    ir=k,
                    ax=ax,
                    cmap="viridis",
                    vmin=0,
                    vmax=1,
                    title=title if row == 0 else "",
                    show_radius=False,
                    add_colorbar=False,
                    note_medians=None,
                    fts=13,
                )
                if row < len(heights) - 1:
                    ax.set_xlabel("")
                    ax.tick_params(axis="x", labelbottom=False)
                if i or col:
                    ax.set_ylabel("")
                    ax.tick_params(axis="y", labelleft=False)
                if not col:
                    ax.text(0, 0, f"{h[k]:.0f} km", transform=ax.transAxes, fontsize=11)
    bar = fig.colorbar(
        axes[0, 0]._mars_currents_cmesh,
        cax=fig.add_axes([0.3, 0.038, 0.4, 0.011]),
        orientation="horizontal",
        extend="max",
    )
    bar.set_label(r"$|\nabla\cdot\mathbf{B}|/|\nabla\times\mathbf{B}|$", fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + ext), dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickles", type=Path, nargs="+")
    paths = parser.parse_args().pickles
    out = Path(mkdtemp(prefix="maps-", dir=paths[0].parent))
    print(out, flush=True)
    grids = []
    for path in paths:
        grid = Grid.from_file(path)
        if (
            not hasattr(grid, "divB_curlB_raw")
            or getattr(grid, "current_density_projection_field", None) != "Bsm"
        ):
            grid.current_densities(smoothed=True)
        plot([grid], out / ("ratio-" + path.stem.replace(".", "_")))
        grids.append(grid)
    if len(grids) > 1:
        plot(grids, out / "overview")
