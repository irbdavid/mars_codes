import matplotlib.pyplot as plt
import numpy as np
import pytest

from paper import current_profiles


def test_dayside_profile_limits_follow_visible_currents(monkeypatch):
    def plot_current(dimension, *, grid, theta, ax, prefix, **kwargs):
        plt.sca(ax)
        radius = np.array([1.1, 1.5, 2.8])
        scale = 1 if dimension == "r" else 10
        current = scale * np.array([grid, grid + theta[0], 200.0])
        ax.plot(radius, current, label=prefix)
        ax.fill_between(radius, current - 100, current + 100)

    monkeypatch.setattr(current_profiles, "radial_current_profile2", plot_current)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)
    current_profiles.plot_profile(
        loaded_grids={"All": -2, "NH": 4},
        names=["All", "NH"],
        grid_colors={"All": "C0", "NH": "C1"},
    )
    fig = plt.gcf()
    try:
        for row, scale in enumerate((1, 10)):
            limits = [ax.get_ylim() for ax in fig.axes[row * 3 : row * 3 + 3]]
            low, high = limits[0]
            assert low < -2 * scale
            assert high > (4 + 2 * np.pi / 3) * scale
            assert high < 10 * scale
            assert low > -4 * scale
            for other in limits[1:]:
                assert other == pytest.approx((low, high))
    finally:
        plt.close(fig)
