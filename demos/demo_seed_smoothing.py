## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.
"""
Save a figure that compares three amounts of smoothing of the noise that seeds the LIC, which sets the width of the brush strokes.

Run it with `uv run demos/demo_seed_smoothing.py`, with LaTeX installed; the figure is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
from matplotlib import pyplot as mpl_plot

## local
from vegtamr import lic
from vegtamr.utils import plots, vfields

##
## === CONSTANTS
##

SAVE_TO_GALLERY = False  # `True` saves a larger version to `gallery/`
OUTPUT_DIR = Path(__file__).parents[1] / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
DPI = 300 if SAVE_TO_GALLERY else 150

##
## === PROGRAM MAIN
##


def main() -> None:
    mpl_plot.rcParams["text.usetex"] = True
    print("Running demo script...")
    num_cells = 500
    vfield_config = vfields.generate_swirls_vfield(
        num_cells=num_cells,
        num_swirls=4,
    )
    vfield = vfield_config.vfield
    bounds_rows = vfield_config.bounds_rows
    bounds_cols = vfield_config.bounds_cols
    streamlength = vfield_config.streamlength
    seed_smoothing_sigmas = [0.0, 1.0, 3.0]
    num_cols = len(seed_smoothing_sigmas)
    axis_length = 2.5
    figure, axs_row = mpl_plot.subplots(
        nrows=1,
        ncols=num_cols,
        figsize=(num_cols * axis_length, axis_length),
    )
    figure.subplots_adjust(wspace=0.05)
    print("Computing LIC...")
    for col_index, seed_smoothing_sigma in enumerate(seed_smoothing_sigmas):
        sfield = lic.compute_lic_with_postprocessing(
            vfield=vfield,
            streamlength=streamlength,
            filter_sigma=5e-2 * num_cells,
            use_filter=True,
            use_equalize=True,
            seed_smoothing_sigma=seed_smoothing_sigma,
            verbose=False,
        )
        print(f"Plotting axs_row[{col_index}]")
        ax = axs_row[col_index]
        plots.plot_lic(
            ax=ax,
            sfield=sfield,
            vfield=vfield,
            bounds_rows=bounds_rows,
            bounds_cols=bounds_cols,
            cmap_name="pink",
            cmap_range=(0.0, 0.75),
        )
        ax.set_title(
            rf"$\sigma_\mathrm{{seed}} = {seed_smoothing_sigma:.1f} \;\mathrm{{pixels}}$",
            fontsize=10,
        )
    white_transparent_box = {
        "facecolor": "white",
        "edgecolor": "white",
        "boxstyle": "round,pad=0.3",
        "alpha": 0.75,
    }
    axs_row[0].text(
        0.05,
        0.95,
        rf"$N_\mathrm{{pixels}} = {num_cells}$",
        ha="left",
        va="top",
        transform=axs_row[0].transAxes,
        bbox=white_transparent_box,
    )
    print("Saving figure...")
    figure_path = OUTPUT_DIR / "effect_of_seed_smoothing.png"
    figure.savefig(
        figure_path,
        dpi=DPI,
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
