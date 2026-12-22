# Paper Grids and figures

## Default paper run

The default run is `$MARS_CURRENTS_DATA_ROOT/paper_grids_n20_75km_from125`.
All five Grids use 75 km shells with edges at 125, 200, 275 km and so on
through 6,650 km. The Grid builder keeps every twentieth original daily MAG
record after rotation of the shared 1 Hz master.

To regenerate figures from the existing default Grids, run from the
repository root and choose a new output directory.

```bash
export MARS_CURRENTS_DATA_ROOT="$(pwd)/../data"
uv run python -m paper.build_figures --output "$MARS_CURRENTS_DATA_ROOT/paper_figures_refresh"
```

To rebuild the Grids and figures using the same settings, use a fresh run
directory with links to the existing master and its metadata.

```bash
(
  set -e
  export MARS_CURRENTS_PAPER_RUN="$MARS_CURRENTS_DATA_ROOT/paper_grids_rebuild"
  mkdir "$MARS_CURRENTS_PAPER_RUN"
  ln -s ../paper_grids_1hz/master.csv ../paper_grids_1hz/master.json "$MARS_CURRENTS_PAPER_RUN/"
  uv run python -m paper.build_grids --workers 4
  uv run python -m paper.build_figures
)
```

## Generate a new master

Run [the master builder](build_master_mse.py) when the 1 Hz master needs
rebuilding or the rotation settings need changing. The data root must contain
`mag_transfer/mag_ss1s/l2`, `maven_orbits.txt`, `maven_time_frames.tm`, its
referenced kernels and `drivers_merge_l2_hires_recent.txt`.

```bash
(
  set -e
  export MARS_CURRENTS_PAPER_RUN="$MARS_CURRENTS_DATA_ROOT/paper_grids_from_raw"
  uv run python -m paper.build_master_mse --workers 5
  uv run python -m paper.build_grids --workers 4
  uv run python -m paper.build_figures
)
```

The master builder creates a new run directory. The [Grid builder](build_grids.py)
checks the master checksum and publishes the five Grids together under `grids/`.
Both builders and the figure runner accept `--run PATH`. Use the same path for
each stage. Pick a fresh directory for a new build or figure export.

Both builders default to a single worker. Extra workers process complete
groups of passes or independent sections of the master, then combine the
results in observation order. All measurements in each cell are combined
before averaging and smoothing. The long gaps inside the shock can be split
once they exceed the longest orbit in the orbit table, when the upstream
clock can no longer be carried forward.

[The figure runner](build_figures.py) checks the Grid, driver and master
metadata hashes. It runs each plotting script in a separate process and
collects the 12 computed paper PDFs in `figures/PaperFigures/`. Figures 1 and
2 are manual sketches. The supporting plots and scientific tables are in
`figures/`. Use `--output PATH` for another fresh figure directory. A run
leaves existing PDFs and the source Grids untouched.

The scripts retain their existing scientific choices. In particular,
`current_profiles.py` uses 3389.5 km to convert profile areas and the default
1.2 mV/m electric field for dayside power. The dynamic-pressure maps use
the three fixed fields in `pdyn_comparisons.py`. The incident-power table's
`observed_power_mw` values are historical inputs. Its inferred radii depend
on those inputs.

## Change the sampling or geometry

Use `--sample-stride 1` on the Grid builder for full-cadence gridding.
The default `--sample-stride 20` keeps original daily MAG rows 0, 20, 40, …
before validity, spatial and population cuts. It holds the 1 Hz crossings and
clock angles fixed. The master builder's `--stride 20` samples before
estimating crossings and angles. Gridding that master requires
`--sample-stride 1` because those records are already sampled.

Use `--radial-spacing-km` and `--inner-altitude-km` to change the shell width
and first edge. The builder rounds the outer edge to the nearest whole shell.
Altitudes are measured above the Grid's 3,396 km reference radius.

## What enters each Grid?

1. **Sample the MAG record.** The default dates are 2014-10-11 through
   2020-08-14, inclusive UTC days. Choose the latest available revision per
   day. The master keeps all 1 Hz records by default. The median window is
   `round(median_seconds / stride)` samples, with a default of 300 samples at
   1 Hz. This duration is nominal because gaps can change the elapsed time.
2. **Rotate once.** Use the time-ordered record from both geographic hemispheres
   to determine bow-shock crossings and upstream clock angles. Removing southern
   observations here can remove the pass needed for the following northern
   observations. Apply 4° aberration once. The master retains both sides of
   the shock, including samples without a valid rotation.
3. **Select All.** Take every twentieth original daily record from the rotated
   master. Require a finite clock angle and finite MSE vectors and coordinates
   in the common Grid domain. The default geometry uses 87 shells of 75 km
   between 125 and 6,650 km altitude, Δθ = 10° and Δφ = 18°. The first shell
   spans 125 < h ≤ 200 km. Bins include their upper edges.
4. **Select geographic NH from All.** Require `Z_iau_mars > 0`. SPICE transforms
   the original MSO position at each observation time into the Mars body-fixed
   frame. MSE Z describes a different hemisphere. The northern fraction is a
   diagnostic that depends on orbital coverage.
5. **Select pressure groups independently from All.** Compute the quartiles
   of finite driver pressures during the master interval with NumPy's
   `median_unbiased` method. Driver speeds are in km/s. Average duplicate times
   before interpolating pressure linearly to MAG times. This bridges internal
   gaps. Times outside driver coverage are `unknown` and remain eligible for NH.

| Grid file | Additional condition on All |
|---|---|
| `grid_all.pickle` | None |
| `grid_NH.pickle` | Geographic Z > 0 |
| `grid_low_pdyn.pickle` | Pressure < Q1 |
| `grid_intermediate_pdyn.pickle` | Q1 ≤ pressure ≤ Q3 |
| `grid_high_pdyn.pickle` | Pressure > Q3 |

## Trace a measurement

- `master.json` records settings, input files and hashes, missing days, kernels
  and totals. Its `files` list maps each
  zero-based `file_id` to an STS file. `row` counts data records from zero
  before sampling. Use both fields together to identify a measurement.
- `master.csv` contains those IDs, SPICE ET seconds, original MSO and rotated
  MSE vectors, `loc` (1 outside the shock), clock angle, geographic Z and
  `valid_mse`. Positions use a 3396.0 km Mars radius, fields use nT and angles
  use radians. Each time comes from the record's year and fractional day.
- `grids/membership.csv` contains one row per All sample, its IDs, ET, NH flag,
  pressure in nPa and pressure group. Join to the master on `file_id, row`.
- `grids/manifest.json` gives the master and driver hashes, pressure limits,
  shell centres, counts by shell, finite current counts and output hashes.
  Each Grid stores the master hash and selection in `data_source`. The builder
  checks every cell against its selected rows and verifies that NH never
  exceeds All and that pressure groups plus unknowns account for All.

## Figure workflows

Run figure scripts separately, for example `uv run python paper/current_profiles.py`.
The [examples](../examples/README.md) include historical filenames and are
independent of the paper build.

- `build_pdyn_grids.py` retains its original name for imports. It now provides
  pressure definitions and produces solar-wind diagnostics only.
- `pdyn_comparisons.py` compares the pressure-selected grids and reports the
  incident solar-wind power estimates used in the paper.
- `current_profiles.py` and `radial_profiles.ipynb` generate current-density and
  integrated-current profiles.
- `sza_plots.py` produces solar-zenith-angle and altitude panels.
- `azimuth.py`, `various_figures.py`, and `fine_grid.py` contain supporting map
  and higher-resolution figure workflows.
- `move_figures.py` gathers selected outputs into the paper-figure directory.  
  In some cases, further processing/editing is done manually.

## Figure-movie helper

`pdfs_to_movie.py` converts PDF pages or PNG images into an H.264 MP4 with hard
cuts between frames. For example:

```bash
uv run python paper/pdfs_to_movie.py figure_01.pdf figure_02.pdf \
    --output figures.mp4 --seconds-per-page 0.5
```

The helper requires `ffmpeg` and Poppler's `pdftoppm`. Run it with `--help` for
input ordering, resolution, duration, and overwrite options.
