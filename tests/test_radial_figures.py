"""Small input and figure checks independent of the MAVEN archive."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from paper.build_radial_grids import COLUMNS, split_orbits
from paper.radial_histograms import pool, plot_ramstad
from paper.radial_cross_validation import score


def test_master_uses_valid_rows_and_original_stride(tmp_path):
    source = tmp_path / "master.csv"
    (tmp_path / "master.json").write_text(json.dumps({"stride": 1}))
    frame = pd.DataFrame(np.ones((6, len(COLUMNS))), columns=COLUMNS)
    frame["R_mse"] = 1.2
    frame["time"] = [1, 2, 3, 4, 5, 6]
    frame["Bx_mse"] = frame["time"]
    frame["valid_mse"] = [True, True, False, True, True, True]
    frame["row"] = range(6)
    frame.to_csv(source, index=False)
    orbits = tmp_path / "orbits.csv"
    orbits.write_text("ORBIT_NUMBER,START_ET,FINISH_ET\n2,0,5\n3,5,8\n")
    split_orbits(source, orbits, tmp_path, sample_stride=2)
    assert pd.read_csv(tmp_path / "even.csv").Bx_mse.tolist() == [1]
    assert pd.read_csv(tmp_path / "odd.csv").Bx_mse.tolist() == [5]


def test_pool_includes_between_orbit_scatter_without_samples():
    def half(label, offset):
        g = SimpleNamespace(
            orbit_parity=label,
            measurement_counts=np.array([2.0]),
            r=[1],
            th=[1],
            phi=[1],
            sync_cell_fields_from_grid=lambda _: None,
            smooth_magnetic_field=lambda: None,
        )
        for key in ("Br", "Bth", "Bphi"):
            setattr(g, key, np.array([offset + 1.0]))
            setattr(g, "sigma_" + key, np.array([1.0]))
        return g

    even = half("even", 0)
    pool(even, half("odd", 4))
    np.testing.assert_allclose(even.Br, 3.0)
    np.testing.assert_allclose(even.sigma_Br, np.std([0, 2, 4, 6], ddof=1) / 2)


def test_horizontal_score_uses_both_directions_and_shared_cells():
    target = SimpleNamespace(radius_km=3396, th=np.array([np.pi / 2]), phi=[0, 1])
    heights = np.arange(322.4, 1500, 25)
    common = np.ones((2, 1, len(heights)), dtype=bool)
    common[1] = False
    maps = {}
    for half, val in (("even", 0.0), ("odd", 1.0)):
        v = np.broadcast_to([99 * val, 3 * val, 4 * val], (*common.shape, 3))
        maps[25, half] = dict(raw_B=v, B=v, J=v)
    df = score(target, heights, maps, common, [25])
    np.testing.assert_allclose(df.J_horizontal, 5)
    np.testing.assert_allclose(df.coverage_pct, 50)


def test_ramstad_lines_and_outputs(tmp_path, monkeypatch):
    x = np.array([[[0.1, 0.5]]])
    np.savez(
        tmp_path / "smoothed-50.npz",
        height=[500, 1200],
        div_b=x * 1e-6,
        component=x[..., None],
    )
    lines = []
    from matplotlib.axes import Axes

    original = Axes.axvline

    def capture(self, x, **kw):
        lines.append(x)
        return original(self, x, **kw)

    monkeypatch.setattr(Axes, "axvline", capture)
    plot_ramstad(tmp_path, tmp_path)
    np.testing.assert_allclose(lines, [1.7e-7, 0.133, 7.3e-7, 0.264])
    for ext in ("pdf", "png"):
        assert (tmp_path / f"ramstad-comparison.{ext}").stat().st_size > 0
