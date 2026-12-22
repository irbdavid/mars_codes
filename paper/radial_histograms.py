"""Recombine paired grids and compare field/current diagnostics by radial width.

Run python -m paper.radial_histograms RUN_DIRECTORY. The calculation uses the
standard errors already estimated by Grid, including its approximation for
smoothed fields. Each finite native bin counts once per metric, except for
the component distribution, which counts each finite component once.
"""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator
import numpy as np
import pandas as pd

from mars_currents.grid import Grid, div


def pool(even, odd):
    """Combine sample means and standard errors including between-half scatter."""
    for name in ("r", "phi", "th"):
        np.testing.assert_array_equal(getattr(even, name), getattr(odd, name))
    if (even.orbit_parity, odd.orbit_parity) != ("even", "odd"):
        raise ValueError("Expected complementary even and odd grids")
    n, m = (np.nan_to_num(g.measurement_counts) for g in (even, odd))
    count = n + m
    for field in ("Br", "Bth", "Bphi"):
        a, b = (
            np.where(k > 0, getattr(g, field), 0.0) for k, g in ((n, even), (m, odd))
        )
        var = sum(
            np.where(k > 1, k * (k - 1) * getattr(g, "sigma_" + field) ** 2, 0.0)
            for k, g in ((n, even), (m, odd))
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (a * n + b * m) / count
            ss = var + n * m / count * (a - b) ** 2
            sem = np.where(count > 1, np.sqrt(ss / (count * (count - 1))), np.nan)
        setattr(even, field, mean)
        setattr(even, "sigma_" + field, sem)
    even.measurement_counts = np.where(count > 0, count, np.nan)
    even.sync_cell_fields_from_grid(
        ("Br", "Bth", "Bphi", "sigma_Br", "sigma_Bth", "sigma_Bphi")
    )
    even.smooth_magnetic_field()


def diagnostics(grid, smoothed):
    """Calculate ratios on native cells in SI length units."""
    field = "Bsm" if smoothed else "B"
    with np.errstate(divide="ignore", invalid="ignore"):
        grid.current_densities(smoothed=smoothed)
        j = np.stack([getattr(grid, "J" + x) for x in ("r", "th", "phi")], axis=-1)
        s = np.stack(
            [getattr(grid, "sigma_J" + x) for x in ("r", "th", "phi")], axis=-1
        )
        b = np.stack([getattr(grid, field + x) for x in ("r", "th", "phi")], axis=-1)
        divergence = np.full(grid.shape, np.nan)
        for c in grid.cells:
            divergence[c.phi_idx, c.th_idx, c.r_idx] = abs(div(c, field=field)) / (
                1000 * grid.radius_km
            )
        return dict(
            div_b=divergence / np.linalg.norm(b, axis=-1),
            div_curl=grid.divB_curlB.copy(),
            component=s / np.abs(j),
            vector=np.linalg.norm(s, axis=-1) / np.linalg.norm(j, axis=-1),
        )


def calculate(directory, out):
    run = json.loads((directory / "run.json").read_text())
    if run["selection"]["invalid_vectors"]:
        raise ValueError("Pooled SEM requires complete measurements")
    for pair in sorted(run["pairs"], key=lambda p: p["width_km"], reverse=True):
        w = pair["width_km"]
        g = Grid.from_file(directory / pair["even"])
        other = Grid.from_file(directory / pair["odd"])
        pool(g, other)
        del other
        assert np.nansum(g.measurement_counts) == sum(
            run[x]["samples"] for x in ("even", "odd")
        )
        h = (g.r - 1) * g.radius_km
        for smoothed, label in [(True, "smoothed"), (False, "raw")]:
            data = diagnostics(g, smoothed)
            np.savez_compressed(out / f"{label}-{w:g}.npz", height=h, width=w, **data)
        print(w, flush=True)
        del g
        gc.collect()


METRICS = {
    "div_b": (r"$|\nabla\cdot\mathbf{B}|/|\mathbf{B}|$ [m$^{-1}$]", (-11, -3)),
    "component": (r"$\sigma_{J_i}/|J_i|$  ($i=r,\theta,\phi$)", (-3, 4)),
    "div_curl": (r"$|\nabla\cdot\mathbf{B}|/|\nabla\times\mathbf{B}|$", (-4, 2)),
    "vector": (r"$\sqrt{\sum_i\sigma_{J_i}^2}/|\mathbf{J}|$", (-3, 3)),
}
RANGES = {
    "all": (84.9, 6484.9),
    "below1500": (84.9, 1500),
    "below1000": (84.9, 1000),
    "310-1500": (309.9, 1500),
}
DISPLAY = (25, 50, 75, 150)


def summarize(out, cache=None):
    """Render native-cell distributions from saved diagnostics."""
    cache = out if cache is None else cache
    for field in ("raw", "smoothed"):
        if not any((cache / f"{field}-{w}.npz").is_file() for w in DISPLAY):
            raise ValueError(
                f"No {field} diagnostics for the displayed widths {DISPLAY} in {cache}"
            )
    rows = []
    for field in ("raw", "smoothed"):
        for region, (lo, hi) in RANGES.items():
            fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
            for path in sorted(
                cache.glob(field + "-*.npz"), key=lambda x: float(x.stem.split("-")[1])
            ):
                with np.load(path) as data:
                    w = float(data["width"])
                    take = (data["height"] >= lo) & (data["height"] < hi)
                    for i, (key, (xlabel, limits)) in enumerate(METRICS.items()):
                        values = data[key][:, :, take].ravel()
                        x = values[np.isfinite(values)]
                        edges = np.logspace(*limits, 61)
                        counts = np.histogram(x, edges)[0]
                        if not len(x):
                            raise ValueError(f"No finite {key} for {region} in {path}")
                        q1, med, q3 = np.percentile(x, [25, 50, 75])
                        positive = x[x > 0]
                        rows.append(
                            dict(
                                field=field,
                                region=region,
                                width_km=w,
                                metric=key,
                                n=len(x),
                                total=len(values),
                                q25=q1,
                                median=med,
                                median_signal_to_error=(
                                    np.median(1 / positive)
                                    if key in ("component", "vector") and positive.size
                                    else np.nan
                                ),
                                q75=q3,
                                below_one_pct=100 * np.mean(x < 1),
                                outside_plot=len(x) - counts.sum(),
                            )
                        )
                        if w not in DISPLAY:
                            continue
                        ax = axes.flat[i]
                        ax.stairs(
                            100 * counts / len(x),
                            edges,
                            label=f"{w:g} km",
                            lw=1.6,
                            color=("C0", "k", "C1", "C2")[DISPLAY.index(w)],
                        )
                        ax.set_xscale("log")
                        ax.set_xlim(edges[0], edges[-1])
                        ax.set_xlabel(xlabel, fontsize=13)
                        ax.set_ylabel(
                            "Components [%]" if key == "component" else "Cells [%]",
                            fontsize=12,
                        )
                        ax.set_title(f"{chr(97 + i)})", loc="left", fontsize=13)
            axes[0, 0].legend(frameon=False, fontsize=10, loc="upper left")
            span = "all altitudes" if region == "all" else f"{lo:g}–{hi:g} km"
            fig.suptitle(f"{field.capitalize()} B, {span}", fontsize=13)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(
                    out / f"{field}-{region}.{ext}", dpi=180, bbox_inches="tight"
                )
            plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out / "statistics.csv", index=False)
    plot_medians(df, out)
    plot_medians(df, out, signal_to_error=True)
    plot_ramstad(cache, out)
    return df


def plot_medians(df, out, *, signal_to_error=False):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, (metric, (label, _)) in enumerate(METRICS.items()):
        ax = axes.flat[i]
        value = "median"
        if signal_to_error and metric in ("component", "vector"):
            value = "median_signal_to_error"
            label = (
                r"$|J_i|/\sigma_{J_i}$"
                if metric == "component"
                else r"$|\mathbf{J}|/\sqrt{\sum_i \sigma_{J_i}^2}$"
            )
        if metric == "div_b":
            label = r"$|\nabla\cdot\mathbf{B}|/|\mathbf{B}|$ [$10^{-6}$ m$^{-1}$]"
        for field, color in (("raw", "C0"), ("smoothed", "k")):
            for region, title, style in (
                ("all", "all altitudes", "o-"),
                ("below1500", "below 1500 km", "s--"),
            ):
                data = df[
                    (df.metric == metric) & (df.region == region) & (df.field == field)
                ]
                ax.plot(
                    data.width_km,
                    data[value] * (1e6 if metric == "div_b" else 1),
                    style,
                    color=color,
                    ms=4,
                    label=f"{field.capitalize()} B, {title}",
                )
        ax.set_title(f"{chr(97 + i)})", loc="left", fontsize=14)
        ax.set_ylabel(label, fontsize=14)
        ax.set_xlabel(r"$\Delta r$ [km]", fontsize=14)
        ax.set_xticks(data.width_km, [f"{w:g}" for w in data.width_km])
        ax.get_xticklabels()[0].set_ha("right")
        if metric != "div_curl":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    stem = "medians-signal-to-error" if signal_to_error else "medians"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ramstad(cache, out):
    """Compare with the two published medians in Ramstad et al. (2020), Fig. S3.

    DOI 10.1038/s41550-020-1099-y. Each pair is divergence/field in inverse
    metres and pooled relative component uncertainty as a fraction.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for row, (limit, reference) in enumerate(
        ((np.inf, (1.7e-7, 0.133)), (1000, (7.3e-7, 0.264)))
    ):
        for col, (metric, label, exponents) in enumerate(
            (
                (
                    "div_b",
                    r"$|\nabla\cdot\mathbf{B}|/|\mathbf{B}|$ [m$^{-1}$]",
                    (-10, -5),
                ),
                ("component", r"$\sigma_{J_i}/|J_i|$  ($i=r,\theta,\phi$)", (-3, 2)),
            )
        ):
            ax = axes[row, col]
            for width, color in zip(DISPLAY, ("C0", "k", "C1", "C2")):
                if not (cache / f"smoothed-{width}.npz").exists():
                    continue
                with np.load(cache / f"smoothed-{width}.npz") as data:
                    values = data[metric][:, :, data["height"] < limit].ravel()
                values = values[np.isfinite(values)]
                count, edges = np.histogram(values, np.logspace(*exponents, 51))
                ax.stairs(
                    count * 100 / values.size,
                    edges,
                    label=f"{width} km",
                    lw=1.6,
                    color=color,
                )
            ref = reference[col]
            coefficient, exponent = f"{ref:.1e}".split("e")
            ax.axvline(
                ref, ls="--", color="0.35", lw=1.5, label="Ramstad et al. median"
            )
            ax.set_xscale("log")
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(bottom=0)
            ax.set_title("All altitudes" if not row else "Below 1000 km", fontsize=13)
            ax.set_title("abcd"[row * 2 + col] + ")", loc="left", fontsize=13)
            ax.set_xlabel(label, fontsize=13)
            ax.set_ylabel("Components [%]" if col else "Cells [%]", fontsize=12)
            ax.text(
                0.025,
                0.935,
                ("0.2" if not row else "0.1")
                + r" $R_\mathrm{M}$ median"
                + "\n"
                + (
                    f"{ref:.1%}"
                    if col
                    else rf"${coefficient}\times10^{{{int(exponent)}}}$" + r" m$^{-1}$"
                ),
                transform=ax.transAxes,
                va="top",
                fontsize=10,
                color="0.25",
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / ("ramstad-comparison." + ext), bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Read existing raw- and smoothed-*.npz diagnostics instead of paired Grids.",
    )
    args = parser.parse_args()
    output = Path(tempfile.mkdtemp(prefix="histograms-", dir=args.directory))
    print(output, flush=True)
    if not args.cached:
        calculate(args.directory, output)
    summarize(output, args.directory if args.cached else output)
