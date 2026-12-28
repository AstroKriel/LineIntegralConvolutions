## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.
"""
Save a figure of the LIC of two vector fields: a pattern of swirls, and the modified Lotka-Volterra equations.

Run it with `uv run demos/demo_lic.py`; the figures are saved next to it. To make the ones in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
import time

from pathlib import Path

## third-party
from matplotlib import pyplot as mpl_plot

## local
from vegtamr import lic
from vegtamr.utils import plots, vfields

##
## === CONSTANTS
##

SAVE_TO_GALLERY = False  # `True` saves a finer, larger version to `gallery/`
OUTPUT_DIR = Path(__file__).parents[1] / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_CELLS = 1000 if SAVE_TO_GALLERY else 500
DPI = 300 if SAVE_TO_GALLERY else 150

##
## === HELPER FUNCTIONS
##


def render_lic_figure(
    *,
    vfield_config: vfields.VectorFieldConfig,
) -> None:
    vfield = vfield_config.vfield
    streamlength = vfield_config.streamlength
    bounds_rows = vfield_config.bounds_rows
    bounds_cols = vfield_config.bounds_cols
    vfield_name = vfield_config.name
    ## apply the LIC multiple times: equivalent to applying several passes with a paint brush.
    ## note: `backend` options are listed in `lic.Backends`
    print(f"Computing LIC for `{vfield_name}`...")
    start_time = time.perf_counter()
    sfield = lic.compute_lic_with_postprocessing(
        vfield=vfield,
        streamlength=streamlength,
        num_lic_passes=3,
        use_filter=True,
        filter_sigma=5e-2 * NUM_CELLS,  # approx width of LIC tubes
        use_equalize=True,
    )
    elapsed_time = time.perf_counter() - start_time
    print(f"LIC execution took {elapsed_time:.3f} seconds.")
    print("Plotting data...")
    figure, ax = mpl_plot.subplots()
    plots.plot_lic(
        ax=ax,
        sfield=sfield,
        vfield=vfield,
        cmap_name="pink",
        cmap_range=(0.0, 0.75),
        bounds_rows=bounds_rows,
        bounds_cols=bounds_cols,
        overlay_streamlines=False,
        streamline_colour="royalblue",
        streamline_alpha=0.75,
    )
    print("Saving figure...")
    figure_path = OUTPUT_DIR / f"lic_{vfield_name}.png"
    figure.savefig(
        figure_path,
        dpi=DPI,
        bbox_inches="tight",
    )
    mpl_plot.close(figure)
    print("Saved:", figure_path)


##
## === PROGRAM MAIN
##


def main() -> None:
    print("Running demo script...")
    vfield_configs = [
        vfields.generate_swirls_vfield(num_cells=NUM_CELLS),
        vfields.generate_lotka_volterra_vfield(num_cells=NUM_CELLS),
    ]
    for vfield_config in vfield_configs:
        render_lic_figure(
            vfield_config=vfield_config,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
