"""Collect the twelve computed paper figures. Figures 1 and 2 are manual sketches."""

import shutil

from mars_currents import config as cfg

figurenames = {
    "All_B.pdf": "grid_all-SmoothedB.pdf",
    "All_J.pdf": "grid_all-Currents.pdf",
    "NH_B.pdf": "grid_NH-SmoothedB.pdf",
    "NH_J.pdf": "grid_NH-Currents.pdf",
    "SWDist.pdf": "paper_solar_wind_distributions.pdf",
    "Pdyn_B.pdf": "BsmrPdyn.pdf",
    "Pdyn_J.pdf": "JthPdyn.pdf",
    "Pdyn_JdotE.pdf": "JdotEPdyn.pdf",
    "DaysideI.pdf": "NH_tail_currents_dayside.pdf",
    "DaysideJdotE.pdf": "PowerProfile_All__NH__High__Intermediate__Low_.pdf",
    "DistJdotE.pdf": "JdotEPdyn_distributions.pdf",
    "DistJth.pdf": "JthPdyn_distributions.pdf",
}


def collect(source_dir, outdir):
    """Use only the plots from one run. Fail if a required plot is missing."""
    sources = {name: source_dir / filename for name, filename in figurenames.items()}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    outdir.mkdir(parents=True, exist_ok=False)
    for name, path in sources.items():
        shutil.copy2(path, outdir / name)


if __name__ == "__main__":
    collect(cfg.PLOTS, cfg.PLOTS / "PaperFigures")
