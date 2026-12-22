import os
from pathlib import Path

DATA_ROOT = Path(
    os.getenv(
        "MARS_CURRENTS_DATA_ROOT",
        Path.cwd() / "data",
    )
).expanduser()
DATA = DATA_ROOT
MAG_DATA = DATA_ROOT / "mag_transfer"
RESULTS = DATA_ROOT
KERNELS = DATA_ROOT
PLOTS = Path(os.getenv("MARS_CURRENTS_PLOTS", DATA_ROOT)).expanduser()

# A run contains one MSE master and the five Grids derived from it.
PAPER_RUN = Path(
    os.getenv("MARS_CURRENTS_PAPER_RUN", DATA / "paper_grids_n20_75km_from125")
).expanduser()
PAPER_GRIDS = PAPER_RUN / "grids"
