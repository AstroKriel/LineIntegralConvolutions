## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.
"""
Save a figure that compares periodic and open boundaries, for a field that is periodic and one that is not.

Run it with `uv run demos/demo_boundaries.py`; the figure is saved next to it.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

from matplotlib import pyplot as mpl_plot

## local
from vegtamr import lic
from vegtamr.utils import plots, vfields

##
## === CONSTANTS
##

NUM_CELLS = 300

##
## === PROGRAM MAIN
##


def main() -> None:
    print("Running demo script...")
    ## orszag-tang is periodic, so wrapping is right; lotka-volterra is not, so its opposite edges do not match
    vfield_configs = [
        vfields.generate_orszag_tang_vfield(NUM_CELLS),
        vfields.generate_lotka_volterra_vfield(NUM_CELLS),
    ]
    num_rows = len(vfield_configs)
    axis_length = 3.0
    figure, axs_grid = mpl_plot.subplots(
        nrows=num_rows,
        ncols=3,
        figsize=(3 * axis_length, num_rows * axis_length),
    )
    figure.subplots_adjust(
        wspace=0.05,
        hspace=0.1,
    )
    for row_index, vfield_config in enumerate(vfield_configs):
        print(f"Computing LICs for the `{vfield_config.name}` field...")
        periodic_sfield = lic.compute_lic_with_postprocessing(
            vfield=vfield_config.vfield,
            streamlength=vfield_config.streamlength,
            use_periodic_BCs=True,
            verbose=False,
        )
        open_sfield = lic.compute_lic_with_postprocessing(
            vfield=vfield_config.vfield,
            streamlength=vfield_config.streamlength,
            use_periodic_BCs=False,
            verbose=False,
        )
        ## streamlines that never reach an edge are the same either way, so differences sit within a streamlength of it
        difference_sfield = numpy.abs(periodic_sfield - open_sfield)
        axs_row = axs_grid[row_index]
        for ax, sfield in ((axs_row[0], periodic_sfield), (axs_row[1], open_sfield)):
            plots.plot_lic(
                ax=ax,
                sfield=sfield,
                vfield=vfield_config.vfield,
                bounds_rows=vfield_config.bounds_rows,
                bounds_cols=vfield_config.bounds_cols,
                cmap_name="pink",
                cmap_range=(0.0, 0.75),
            )
        difference_image = plots.plot_lic(
            ax=axs_row[2],
            sfield=difference_sfield,
            vfield=vfield_config.vfield,
            bounds_rows=vfield_config.bounds_rows,
            bounds_cols=vfield_config.bounds_cols,
            cmap_name="magma",
        )
        plots.add_colorbar(
            ax=axs_row[2],
            mappable=difference_image,
            label="absolute difference",
        )
        axs_row[0].set_ylabel(
            vfield_config.name.replace(
                "_",
                "-",
            ),
        )
    axs_grid[0, 0].set_title("use_periodic_BCs=True", fontsize=10)
    axs_grid[0, 1].set_title("use_periodic_BCs=False", fontsize=10)
    axs_grid[0, 2].set_title("where they differ", fontsize=10)
    print("Saving figure...")
    script_dir = Path(__file__).parent
    figure_path = script_dir / "effect_of_boundaries.png"
    figure.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )
    mpl_plot.close(figure)
    print("Saved:", figure_path)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
