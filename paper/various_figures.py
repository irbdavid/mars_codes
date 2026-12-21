import matplotlib.pyplot as plt
import numpy as np

import mars_currents.config as cfg
from mars_currents.grid import load_grid
from mars_currents.maps import mollweide_maps

radial_centers = [1.07, 1.11, 1.3, 1.5, 2]
radial_centers = radial_centers[::-1]

print(radial_centers)

savefig_kwargs = dict(bbox_inches="tight", pad_inches=0)

for name in ("all", "NH", "low_pdyn", "intermediate_pdyn", "high_pdyn"):
    grid = load_grid(
        load_from_file=True, file_path=cfg.PAPER_GRIDS / f"grid_{name}.pickle"
    )
    for sm in ("sm", ""):
        mollweide_maps(
            grid,
            maps=[
                "B" + sm + "r",
                "B" + sm + "th",
                "B" + sm + "phi",
                "measurement_counts",
            ],
            maps_names=[r"$B_{r}$", r"$B_{\theta}$", r"$B_{\phi}$", "counts/bin"],
            cb_names=[r"$B \, [nT]$", ""],
            fts=14,
            hw=3,
            hl=4,
            hal=5,
            plots_path=cfg.PLOTS,
            map_type_name="magnetic_field",
            save=False,
            cb_lim=None,
            r_values=radial_centers,
            # fig=fig,
            # ax=_ax,
        )
        if sm == "sm":
            plt.savefig(cfg.PLOTS / f"{grid.file_name}-SmoothedB.pdf", **savefig_kwargs)
        else:
            plt.savefig(cfg.PLOTS / f"{grid.file_name}-RawB.pdf", **savefig_kwargs)
        plt.close()

    mollweide_maps(
        grid,
        maps=["Jr", "Jth", "Jphi", "divB_curlB"],
        maps_names=[
            r"$J_{r}$",
            r"$J_{\theta}$",
            r"$J_{\phi}$",
            r"$|\nabla \cdot B |/ |\nabla \times B|$",
        ],
        cb_names=[r"$J \, [nA/m^{2}]$", ""],
        fts=14,
        hw=3,
        hl=4,
        hal=5,
        plots_path=cfg.PLOTS,
        map_type_name="current_density",
        save=False,
        cb_lim=None,
        r_values=radial_centers,
    )
    plt.savefig(cfg.PLOTS / f"{grid.file_name}-Currents.pdf", **savefig_kwargs)
    plt.close()
