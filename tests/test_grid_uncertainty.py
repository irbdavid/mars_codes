"""Independent-error propagation, without covariance between smoothed cells."""

import numpy as np
import pytest

from mars_currents.grid import Grid, sigma_gradient


@pytest.fixture
def grid():
    g = Grid(dr=0.1, dth_deg=30, dphi_deg=45, r_lim=(1.0, 1.41))
    for component in ("r", "th", "phi"):
        getattr(g, "B" + component).fill(1.0)
        getattr(g, "sigma_B" + component).fill(1.0)
    g.sync_cell_fields_from_grid(
        ("Br", "Bth", "Bphi", "sigma_Br", "sigma_Bth", "sigma_Bphi")
    )
    return g


def middle(g, phi=2):
    return next(c for c in g.cells if (c.phi_idx, c.th_idx, c.r_idx) == (phi, 2, 2))


def test_standard_error_counts_only_valid_observations(grid):
    c = middle(grid)
    assert c.sigma([1, np.nan, 3]) == pytest.approx(1)
    assert np.isnan(c.sigma([np.nan, 3]))
    assert np.isnan(c.sigma([]))


def test_gradient_uses_actual_endpoints(grid):
    c = middle(grid)
    c.sigma_Bphi = 12
    minus, plus = (c.neighbours["r"][i] for i in (-1, 1))
    minus.sigma_Bphi, plus.sigma_Bphi = 3, 4
    assert sigma_gradient(c, "B", "phi", "r") == pytest.approx(5 / (2 * grid.dr))
    plus.Br = np.nan
    assert sigma_gradient(c, "B", "phi", "r") == pytest.approx(
        np.hypot(3, 12) / grid.dr
    )
    minus.Br = np.nan
    assert np.isnan(sigma_gradient(c, "B", "phi", "r"))


def test_gradient_wraps_longitude(grid):
    assert sigma_gradient(middle(grid, 0), "B", "r", "phi") == pytest.approx(
        np.sqrt(2) / (2 * grid.dphi)
    )


def test_smoothing_renormalizes_missing_fields(grid):
    c = middle(grid)
    grid.Br[2, 2, 3] = np.nan
    c.neighbours["r"][1].sigma_Br = np.nan
    c.sigma_Br = 3
    c.sigma_Bth = np.nan
    grid.smooth_magnetic_field()
    assert c.sigma_Bsmr == pytest.approx(np.sqrt(9 + 5) / 6)
    assert np.isnan(grid.sigma_Bsmr[2, 2, 3])
    assert np.isnan(c.sigma_Bsmth)
    assert c.sigma_Bsmphi == pytest.approx(1 / np.sqrt(7))


@pytest.mark.parametrize("smoothed", [False, True])
def test_interior_current_errors(grid, smoothed):
    grid.smooth_magnetic_field()
    grid.current_densities(smoothed=smoothed)
    c = middle(grid)
    r, th = c.r_c, c.th_c
    s = np.sin(th)
    radial = 1 / (2 * grid.dr**2)
    polar = 1 / (2 * (r * grid.dth) ** 2)
    azimuth = 1 / (2 * (r * s * grid.dphi) ** 2)
    variance = np.array(
        [
            polar + azimuth + (np.cos(th) / (r * s)) ** 2,
            radial + azimuth + 1 / r**2,
            radial + polar + 1 / r**2,
        ]
    )
    if smoothed:
        variance /= 7
    expected = np.sqrt(variance) / (1.25663706212e-6 * grid.radius_km * 1000)
    np.testing.assert_allclose([c.sigma_Jr, c.sigma_Jth, c.sigma_Jphi], expected)
    restored = Grid.from_dict(grid.to_dict())
    assert middle(restored).sigma_Bsmr == pytest.approx(1 / np.sqrt(7))
    np.testing.assert_allclose(restored.sigma_Jth, grid.sigma_Jth)
