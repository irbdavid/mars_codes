# Radial sensitivity figures

Run the modules from the repository root with the project environment active.
Each command creates a new output directory and prints its path. Keep the
printed paths for later plotting. Existing results are never overwritten.

## Generate the inputs

Use the shared MSE master, after rotation and before geographic or pressure
selection. Set `MARS_CURRENTS_DATA_ROOT` to the directory containing
`maven_orbits.txt`. For example, to sample every twentieth original daily
record from a 1 Hz master, run

```bash
python -m paper.build_radial_grids \
  --input "$MARS_CURRENTS_DATA_ROOT/paper_grids_1hz/master.csv" \
  --sample-stride 20
```

Omit `--sample-stride` to retain every valid record. Sampling uses the
original daily row number and leaves the master clock angles unchanged.
For the historical study, pass the previous rotated n20 CSV with no further
sampling. These inputs represent different processing choices.

The radial study keeps the original study interval (84.9–6484.9 km),
10° colatitude and 18° longitude bins. It builds separate even and odd
Grids at 12.5, 25, 50, 75, 100, 125, 150 and 200 km. Its run.json and
paired pickles include orbit membership counts. The five population
Grids produced by paper.build_grids cannot replace the orbit pairs.
Full-cadence runs require substantial scratch space for the two CSV files
and memory for per-orbit counts.

## Generate the appendix figures

Set `RUN` to the directory containing run.json and the even/odd pickles.

```bash
python -m paper.radial_cross_validation "$RUN" --exclude-12.5
python -m paper.radial_histograms "$RUN"
```

The first command reproduces the 25–150 km comparison with a 25 km
reference. Omitting `--exclude-12.5` adds 12.5 km and recomputes shared
coverage. Both directions use independent orbit halves, at least five
distinct orbits per cell per half, supported curl neighbours and volume
weighting on the shared target cells. The output includes cross-validation
curves, their CSV and horizontal current maps at three altitudes.

The second command combines the sample counts, means and within- and
between-half sums of squares, then recomputes the currents. It uses all
finite native bins for each diagnostic, with equal weight per bin or per
component. Its PNG and PDF outputs include

- `medians` for relative uncertainty σJ/|J| and the two divergence measures.
- `medians-signal-to-error` for the reciprocal, evaluated before taking
  medians over strictly positive, finite ratios.
- `raw-*` and `smoothed-*` for native-bin histograms.
- `ramstad-comparison` for the smoothed distributions at 25, 50, 75 and
  150 km. Dashed lines are the published medians in
  [Ramstad et al. (2020), Supplementary Fig. 3](https://doi.org/10.1038/s41550-020-1099-y).
  The 0.2 and 0.1 Mars-radius Cartesian grids correspond to the upper
  and lower rows. Our component distributions use spherical components.
  Percentages are relative to all finite entries, including tails outside
  the plotted range.

## Redraw from saved results

Preserve cross-validation.csv and the raw-*.npz and smoothed-*.npz files.
To plot without loading any Grids, supply their respective directories.

```bash
python -m paper.radial_cross_validation "$CURVE_DIR" --cached
python -m paper.radial_histograms "$HISTOGRAM_DIR" --cached
```

The CSV fixes the original widths and coverage. Changing either or
regenerating the current maps requires the paired Grids.
