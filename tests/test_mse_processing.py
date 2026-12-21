from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mars_currents import mse_processing


def test_clock_angles_reports_missing_named_arguments():
    with pytest.raises(ValueError, match="start, end, frame"):
        mse_processing.clock_angles(smooth_factor=3)


def test_crossings_adds_bow_shock_columns():
    df = pd.DataFrame(
        {
            "X": [0.0, 3.0],
            "Y": [0.0, 0.0],
            "Z": [0.0, 0.0],
        },
    )

    processed, idx_ms2sw, idx_sw2ms = mse_processing.crossings(df)

    assert list(processed["loc"]) == [0, 1]
    assert idx_ms2sw == [1]
    assert idx_sw2ms == []
    assert {"R", "r_sp_cyl", "th_sp_cyl", "r_bs"}.issubset(processed.columns)


def test_rotation_to_mse_uses_clock_angle():
    df = pd.DataFrame(
        {
            "clock_angle": [0.0, -np.pi / 2],
            "Bx": [1.0, 0.0],
            "By": [2.0, 1.0],
            "Bz": [3.0, 0.0],
            "X": [1.0, 0.0],
            "Y": [2.0, 1.0],
            "Z": [3.0, 0.0],
        },
    )

    bx, by, bz, x, y, z = mse_processing.rotation_to_mse(df, remove=None)

    assert np.allclose(bx, [1.0, 0.0])
    assert np.allclose(by, [2.0, 0.0])
    assert np.allclose(bz, [3.0, 1.0])
    assert np.allclose(x, [1.0, 0.0])
    assert np.allclose(y, [2.0, 0.0])
    assert np.allclose(z, [3.0, 1.0])


def test_rotated_to_mse_accepts_precomputed_clock_angles():
    df = pd.DataFrame(
        {
            "time": [0.0, 1.0],
            "loc": [0, 1],
            "clock_angle": [0.0, 0.0],
            "Bx": [1.0, 2.0],
            "By": [0.0, 0.0],
            "Bz": [0.0, 0.0],
            "X": [1.0, 2.0],
            "Y": [0.0, 0.0],
            "Z": [0.0, 0.0],
        },
    )

    processed, magnetosphere = mse_processing.rotated_to_mse(
        smooth_factor=3,
        save=(False, ""),
        df=df,
    )

    assert np.allclose(processed["Bx_mse"], [1.0, 2.0])
    assert np.allclose(processed["R_mse"], [1.0, 2.0])
    assert list(magnetosphere.index) == [0]


@pytest.mark.parametrize("index", [[0, 1, 2, 3], [10, 20, 40, 50]])
def test_rejected_crossing_labels_mask_same_samples_on_filtered_frames(index):
    df = pd.DataFrame(
        {name: [1.0, 2.0, 3.0, 4.0] for name in ("X", "Y", "Z", "Bx", "By", "Bz")},
        index=index,
    )
    df["clock_angle"] = 0.0
    components = mse_processing.rotation_to_mse(df, remove=[[index[3], index[1]]])
    for component in components:
        np.testing.assert_allclose(component, [1.0, np.nan, np.nan, 4.0])


@pytest.mark.parametrize(
    "following, expected_inside",
    [(25.0, np.pi / 2), (25.5, np.nan)],
)
def test_clock_angle_carry_respects_orbit_period(following, expected_inside):
    # The first inbound crossing is at ET 5, in a 20-second orbit.
    # There is another complete upstream interval after the gap.
    frame = pd.DataFrame(
        {
            "time": [1.0, 3.0, 5.0, 12.0, following, 27.0, 29.0],
            "loc": [1, 1, 0, 0, 1, 1, 0],
            "By": 1.0,
            "Bz": 0.0,
            "Bx_aber": 0.0,
            "By_aber": 0.0,
            "Bz_aber": 1.0,
        },
        index=[10, 20, 40, 50, 70, 90, 100],
    )
    orbits = pd.DataFrame({"PERIAPSIS_ET": [0.0, 20.0, 40.0]})
    result, rejected = mse_processing.assign_clock_angles(
        frame, orbits, 3, *mse_processing.find_cross_idx(frame)
    )

    assert rejected == []
    assert result.loc[10, "clock_angle"] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(result.loc[50, "clock_angle"], expected_inside)
    assert result.loc[70, "clock_angle"] == pytest.approx(np.pi / 2)


def test_upstream_pass_spanning_periapsis_is_rejected():
    frame = pd.DataFrame(
        {"time": [8.0, 11.0, 13.0], "loc": [1, 1, 0], "By": 0.0, "Bz": 1.0},
        index=[10, 20, 40],
    )
    orbits = pd.DataFrame({"PERIAPSIS_ET": [0.0, 10.0, 20.0]})
    result, rejected = mse_processing.assign_clock_angles(
        frame, orbits, 1, *mse_processing.find_cross_idx(frame)
    )

    assert rejected == [[40, 10]]
    assert result.clock_angle.isna().all()
