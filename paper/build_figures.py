"""Generate the paper figures from one verified set of Grids."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from mars_currents import config as cfg

if __package__:
    from .move_figures import collect
    from .run_files import sha256
else:
    from move_figures import collect
    from run_files import sha256

SCRIPTS = (
    "build_pdyn_grids",  # solar-wind diagnostics only
    "various_figures",
    "current_profiles",
    "pdyn_comparisons",
    "sza_plots",
    "azimuth",
)


def verify_inputs(run):
    """Check the inputs read by the plotting scripts before drawing any panels."""
    grids = run / "grids"
    manifest = json.loads((grids / "manifest.json").read_text())
    inputs = {
        run / "master.json": manifest["master_manifest_sha256"],
        cfg.DATA / "drivers_merge_l2_hires_recent.txt": manifest["driver_sha256"],
    }
    for name, digest in manifest["outputs"].items():
        if name.endswith(".pickle"):
            inputs[grids / name] = digest
    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise ValueError(f"Checksum mismatch for {path}")


def build(run, output=None):
    run = run.resolve()
    output = output or run / "figures"
    if output.exists():
        raise FileExistsError(
            f"Choose a new figure directory. Already present: {output}"
        )
    verify_inputs(run)
    # Start each plot script in a fresh process to release its Grids before
    # loading the next set. Publish only after all scripts have succeeded.
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "figures"
        folder.mkdir()
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            MARS_CURRENTS_DATA_ROOT=str(cfg.DATA.resolve()),
            MARS_CURRENTS_PAPER_RUN=str(run),
            MARS_CURRENTS_PLOTS=str(folder.resolve()),
        )
        for name in SCRIPTS:
            print(f"Running paper.{name}", flush=True)
            result = subprocess.run(
                [sys.executable, "-m", f"paper.{name}"],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            if result.returncode:
                raise RuntimeError(f"paper.{name} failed\n{result.stdout[-4000:]}")
        collect(folder, folder / "PaperFigures")
        folder.rename(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=cfg.PAPER_RUN)
    parser.add_argument(
        "--output", type=Path, help="Fresh directory, defaults to RUN/figures"
    )
    build(**vars(parser.parse_args()))
