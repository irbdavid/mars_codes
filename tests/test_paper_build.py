"""Small, self-contained checks of the paper's sample selection."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mars_currents import mag_files
from mars_currents.grid import Grid
from paper import build_figures
from paper import build_grids as grids
from paper import build_master_mse as master
from paper.move_figures import figurenames
from paper.run_files import sha256


def test_stride_and_year_rollover(tmp_path, monkeypatch):
    path = tmp_path / "mag.sts"
    path.write_text(
        "header\n"
        + "END_OBJECT\n" * 4
        + "2019 0 0 0 0 0 365.5 1 2 3 0 10 20 30\n"
        + "2019 0 0 0 0 0 365.9 4 5 6 0 40 50 60\n"
        + "2020 0 0 0 0 0 1.0 7 8 9 0 70 80 90\n"
    )
    epochs = {"2019-365T00:00:00": 0, "2020-001T00:00:00": 86400}
    monkeypatch.setattr(mag_files.spice, "utc2et", epochs.__getitem__)
    sampled = mag_files.read_mag_day(path, stride=2)
    np.testing.assert_array_equal(sampled, mag_files.read_mag_day(path)[::2])
    np.testing.assert_array_equal(
        sampled, [[43200, 1, 2, 3, 10, 20, 30], [86400, 7, 8, 9, 70, 80, 90]]
    )


def test_southern_upstream_pass_supplies_northern_clock_across_blocks(monkeypatch):
    # In this synthetic orbit, geographic north coincides with positive MSO Y.
    transform = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    monkeypatch.setattr(master.spice, "pxform", lambda src, dst, et: transform)
    t = np.arange(60) * 5000
    outside = np.arange(len(t)) % 5 < 3
    frame = pd.DataFrame(
        dict(
            file_id=0,
            row=np.arange(len(t)),
            time=t,
            Bx=0.0,
            By=1.0,
            Bz=1.0,
            X=np.where(outside, 3.0, 1.1),
            Y=np.where(outside, -0.1, 0.1),
            Z=0.0,
        )
    )
    orbits = pd.DataFrame({"PERIAPSIS_ET": np.arange(-1000, 330000, 25000)})
    classified, _, _ = master.mse.crossings(frame.copy())
    whole = master.rotate(classified, orbits, 1, len(frame))
    blocks = [frame.iloc[:32], frame.iloc[32:47], frame.iloc[47:]]
    pieces = [
        master.rotate(df, orbits, 1, n)
        for df, n in master.complete_passes(blocks, 0, t[-1] + 1)
    ]
    assert len(pieces) > 1
    pd.testing.assert_frame_equal(pd.concat(pieces, ignore_index=True), whole)
    assert whole.loc[4, "Z_iau_mars"] > 0
    assert whole.loc[4, "Z_mse"] < 0
    assert whole.loc[4, "clock_angle"] == pytest.approx(np.pi / 4)
    assert whole.loc[4, "valid_mse"]


def test_master_build_records_validity_and_keeps_source_rows(tmp_path, monkeypatch):
    day = date(2020, 1, 1)
    daily_folder = tmp_path / "mag_ss1s" / "l2" / "2020" / "01"
    daily_folder.mkdir(parents=True)
    sts = daily_folder / "mvn_mag_l2_2020001ss1s_20200101_v01_r01.sts"
    # An incoming pass supplies a clock angle through the inbound crossing.
    # The next inside sample has no following outbound crossing.
    rows = [
        "2020 0 0 0 0 0 1.0 0 1 1 0 10188 0 0",
        "2020 0 0 0 0 0 1.0 0 1 1 0 10188 0 0",
        "2020 0 0 0 0 0 1.25 0 1 1 0 3735.6 0 0",
        "2020 0 0 0 0 0 1.5 0 1 1 0 3735.6 0 0",
        "2020 0 0 0 0 0 2.0 0 1 1 0 3735.6 0 0",
    ]
    sts.write_text("END_OBJECT\n" * 4 + "\n".join(rows) + "\n")
    (tmp_path / "maven_orbits.txt").write_text(
        "header\nheader\nPERIAPSIS_ET\n-1\n80000\n100000\n"
    )
    monkeypatch.setattr(master.cfg, "DATA", tmp_path)
    monkeypatch.setattr(master.cfg, "MAG_DATA", tmp_path)
    monkeypatch.setattr(master.cfg, "KERNELS", tmp_path)
    monkeypatch.setattr(master.spice, "furnsh", lambda path: None)
    monkeypatch.setattr(master.spice, "ktotal", lambda kind: 0)
    epochs = {
        "2020-01-01T00:00:00": 0.0,
        "2020-01-02T00:00:00": 86400.0,
        "2020-001T00:00:00": 0.0,
        "2020-002T00:00:00": 86400.0,
    }
    monkeypatch.setattr(master.spice, "utc2et", epochs.__getitem__)
    monkeypatch.setattr(master.spice, "et2utc", lambda et, *_: str(et))
    monkeypatch.setattr(master.spice, "pxform", lambda *_: np.eye(3))
    run = tmp_path / "run"

    master.build(run, start=day, end=day, median_seconds=3)

    csv = run / "master.csv"
    data = pd.read_csv(csv)
    metadata = json.loads((run / "master.json").read_text())
    assert data.file_id.tolist() == [0, 0, 0, 0]
    assert data.row.tolist() == [0, 1, 2, 3]
    assert data.valid_mse.tolist() == [True, True, True, False]
    assert data.time.tolist() == [0.0, 0.0, 21600.0, 43200.0]
    assert metadata["rows"] == 4
    assert metadata["valid_mse"] == 3
    assert metadata["equal_time_steps"] == 1
    assert metadata["median_samples"] == 3
    assert metadata["stride"] == 1
    assert metadata["master_sha256"] == sha256(csv)
    assert metadata["files"] == [
        {"file_id": 0, "path": str(sts), "sha256": sha256(sts), "sampled": 5}
    ]
    assert not (run / "master.csv.partial").exists()


def test_pressure_ties_and_limits():
    drivers = pd.DataFrame({"et": [1, 1, 3], "p_dyn": [0.0, 2.0, 3.0]})
    pressure = grids.pdyn.pressure_at_mag_times(np.arange(5), drivers)
    np.testing.assert_allclose(pressure, [np.nan, 1, 2, 3, np.nan])
    masks = grids.pdyn.pressure_masks(pressure, (1, 2, 3))
    assert masks["intermediate"].tolist() == [False, True, True, True, False]
    assert not (masks["low"] | masks["high"]).any()


def test_50_km_shells_preserve_the_inner_edge():
    grid = Grid(**grids.radial_geometry(50.0))
    assert len(grid.r) == 130
    np.testing.assert_allclose(np.diff(grid.r) * grid.radius_km, 50.0)
    assert grid.r_bins[0] == pytest.approx(1.035)
    assert (grid.r[-1] + grid.dr / 2 - grid.r_bins[0]) * grid.radius_km == (
        pytest.approx(6500.0)
    )
    assert (grid.dth_deg, grid.dphi_deg) == (10, 18)


def test_75_km_shells_can_start_at_125_km_altitude():
    grid = Grid(**grids.radial_geometry(75.0, inner_altitude_km=125.0))
    edges = np.append(grid.r_bins, grid.r[-1] + grid.dr / 2)
    np.testing.assert_allclose((edges - 1) * grid.radius_km, np.arange(125, 6651, 75))


def test_long_stay_inside_shock_can_be_split_without_changing_angles():
    # One upstream pass at each end, with many orbits inside the shock.
    times = np.arange(120) * 5000
    upstream = (times < 15000) | (times >= 585000)
    frame = pd.DataFrame(
        dict(time=times, X=np.where(upstream, 3.0, 1.1), Y=0, Z=0, By=1, Bz=1)
    )
    orbits = pd.DataFrame({"PERIAPSIS_ET": np.arange(-1000, 650000, 25000)})

    def angles(df):
        classified, outbound, inbound = master.mse.crossings(df.copy())
        result, _ = master.mse.assign_clock_angles(
            classified, orbits, 3, outbound, inbound
        )
        return result.clock_angle

    blocks = [frame.iloc[i : i + 40] for i in range(0, len(frame), 40)]
    passes = list(master.complete_passes(blocks, 0, times[-1] + 1, 25000))
    # Long intervals inside the shock used to turn the manifest count into
    # a NumPy integer, which json.dump rejects after the CSV is complete.
    assert json.dumps(sum(n for _, n in passes)) == str(len(frame))
    parts = [angles(df).iloc[:n] for df, n in passes]
    assert len(parts) > 1
    pd.testing.assert_series_equal(pd.concat(parts, ignore_index=True), angles(frame))


def test_paper_figures_require_a_complete_set_and_fresh_destination(tmp_path):
    output = tmp_path / "PaperFigures"
    for name in figurenames.values():
        (tmp_path / name).write_text(name)
    missing = tmp_path / "grid_NH-Currents.pdf"
    missing.unlink()
    with pytest.raises(FileNotFoundError):
        build_figures.collect(tmp_path, output)
    assert not output.exists()
    missing.write_text("NH")
    build_figures.collect(tmp_path, output)
    assert (output / "NH_J.pdf").read_text() == "NH"
    with pytest.raises(FileExistsError):
        build_figures.collect(tmp_path, output)


def test_five_grids_share_one_master(tmp_path, monkeypatch):
    monkeypatch.setattr(
        grids,
        "GEOMETRY",
        dict(
            dr=0.1,
            dth_deg=45,
            dphi_deg=90,
            r_lim=(1.1, 1.5),
            radius_km=master.RADIUS_KM,
        ),
    )
    drivers = pd.DataFrame({"et": np.arange(1.0, 6.0), "p_dyn": np.arange(1.0, 6.0)})
    source = tmp_path / "drivers.txt"
    drivers.to_csv(source, index=False)
    monkeypatch.setattr(grids.pdyn, "drivers_for_master", lambda metadata: drivers)
    monkeypatch.setattr(grids.pdyn, "SOLAR_WIND_FILE", source)
    frame = pd.DataFrame(
        dict(
            file_id=0,
            row=np.arange(9),
            time=np.arange(9),
            Z_iau_mars=[1, -1, 1, -1, 0, 1, -1, 1, 1],
            valid_mse=True,
            X_mse=1.1,
            Y_mse=0.0,
            Z_mse=0.0,
            R_mse=1.1,
            th_mse=np.pi / 2,
            phi_mse=0.0,
            Bx_mse=np.arange(9.0),
            By_mse=1.0,
            Bz_mse=2.0,
        )
    )
    # Give each population neighbours on every side for current derivatives.
    geometry = Grid(**grids.GEOMETRY)
    copies = []
    for i, cell in enumerate(geometry.cells):
        rows = frame.assign(
            file_id=i, R_mse=cell.r_c, th_mse=cell.th_c, phi_mse=cell.phi_c
        )
        rows.loc[7, "valid_mse"] = False
        rows.loc[8, "R_mse"] = 3.0
        copies.append(rows)
    frame = pd.concat(copies, ignore_index=True).sort_values("time", kind="stable")
    csv = tmp_path / "master.csv"
    frame.to_csv(csv, index=False)
    # Section boundaries can land anywhere in a CSV record. Check that the
    # selected columns and row order survive splitting and reassembly.
    sections = grids.master_sections(csv, workers=4)
    combined = pd.concat(
        [block for section in sections for block in grids.read_section(csv, section)],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(combined, pd.read_csv(csv))
    metadata = dict(
        radius_km=master.RADIUS_KM,
        aberration_deg=master.ABERRATION_DEG,
        master_sha256=sha256(csv),
    )
    (tmp_path / "master.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="stride-1 master"):
        grids.build(tmp_path)
    with pytest.raises(ValueError, match="positive sample stride"):
        grids.build(tmp_path, sample_stride=0)
    csv.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        grids.build(tmp_path, sample_stride=1)
    frame.to_csv(csv, index=False)
    options = dict(sample_stride=1, radial_spacing_km=None, inner_altitude_km=None)
    grids.build(tmp_path, **options)
    out = tmp_path / "grids"
    manifest = json.loads((out / "manifest.json").read_text())
    per_cell = dict(
        all=7, NH=3, low_pdyn=1, intermediate_pdyn=3, high_pdyn=1, unknown=2
    )
    assert manifest["counts"] == {k: v * len(copies) for k, v in per_cell.items()}
    labels = pd.read_csv(out / "membership.csv")
    labels = labels.loc[labels.file_id == 0]
    assert labels.loc[labels.NH, "row"].tolist() == [0, 2, 5]
    assert labels.pressure_group.tolist() == [
        "unknown",
        "low",
        "intermediate",
        "intermediate",
        "intermediate",
        "high",
        "unknown",
    ]
    for name in grids.POPULATIONS:
        grid = Grid.from_file(out / f"grid_{name}.pickle")
        assert metadata["master_sha256"] in grid.data_source
        assert np.nansum(grid.measurement_counts) == manifest["counts"][name]
    split = Grid(**grids.GEOMETRY).bin_frames(
        [frame[frame.row == 0], frame[frame.row.isin([2, 5])]]
    )
    north = Grid.from_file(out / "grid_NH.pickle")
    np.testing.assert_allclose(split.Br, north.Br, equal_nan=True)
    with pytest.raises(FileExistsError):
        grids.build(tmp_path, **options)

    # Interleaved records from different files retain their original phase.
    # Row 8 is selected by the stride but must still fail the domain cut.
    trial = tmp_path / "trial"
    trial.mkdir()
    _, counts = grids.prepare_selections(
        csv,
        grids.pdyn.pressure_series(drivers),
        (1.5, 3, 4.5),
        trial,
        trial,
        sample_stride=2,
    )
    sampled = pd.read_csv(trial / "membership.csv")
    assert sampled.groupby("file_id").row.apply(list).tolist() == [[0, 2, 4, 6]] * len(
        copies
    )
    assert counts["NH"].sum() == 2 * len(copies)
