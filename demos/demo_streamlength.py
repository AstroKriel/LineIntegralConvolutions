## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.
"""
Save a figure that compares streamlengths, each with and without filtering and equalisation.

Run it with `uv run demos/demo_streamlength.py`, with LaTeX installed; the figure is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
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
## === HELPER FUNCTIONS
##


def format_for_latex(
    string: str,
) -> str:
    modified_string = string.replace(" ", r"\ ")
    return rf"$\mathrm{{{modified_string}}}$"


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
    ideal_streamlength = vfield_config.streamlength
    streamlengths = [
        ideal_streamlength / 2,
        ideal_streamlength,
        ideal_streamlength * 4,
    ]
    num_cols = len(streamlengths)
    axis_length = 2.5
    figure, axs_grid = mpl_plot.subplots(
        nrows=3,
        ncols=num_cols,
        figsize=(num_cols * axis_length, 3 * axis_length),
    )
    figure.subplots_adjust(
        wspace=0.05,
        hspace=0.05,
    )
    num_rows = axs_grid.shape[0]
    print("Computing LIC...")
    for row_index in range(num_rows):
        use_filter = row_index > 0
        use_equalize = row_index > 1
        for col_index, streamlength in enumerate(streamlengths):
            sfield = lic.compute_lic_with_postprocessing(
                vfield=vfield,
                streamlength=int(streamlength),
                filter_sigma=5e-2 * num_cells,
                use_filter=use_filter,
                use_equalize=use_equalize,
                verbose=False,
            )
            print(f"Plotting axs_grid[{row_index},{col_index}]")
            ax = axs_grid[row_index, col_index]
            if row_index < num_rows - 1:
                cmap_name = "twilight_shifted"
                cmap_range = None
            else:
                cmap_name = "pink"
                cmap_range = (0.0, 0.75)
            lic_image = plots.plot_lic(
                ax=ax,
                sfield=sfield,
                vfield=vfield,
                bounds_rows=bounds_rows,
                bounds_cols=bounds_cols,
                cmap_name=cmap_name,
                cmap_range=cmap_range,
            )
            if col_index == num_cols - 1:
                if row_index < num_rows - 1:
                    palette_description = "a diverging"
                else:
                    palette_description = "a dark skewed sequential"
                label = format_for_latex(palette_description) + "\n" + format_for_latex("cmap works best")
                plots.add_colorbar(
                    ax=ax,
                    mappable=lic_image,
                    label=label,
                )
    for col_index, streamlength in enumerate(streamlengths):
        axs_grid[0, col_index].set_title(
            rf"$L_\mathrm{{stream}} = {int(streamlength)} \;\mathrm{{pixels}}$",
            fontsize=10,
        )
    white_transparent_box = {
        "facecolor": "white",
        "edgecolor": "white",
        "boxstyle": "round,pad=0.3",
        "alpha": 0.75,
    }
    axs_grid[0, 0].text(
        0.05,
        0.95,
        rf"$N_\mathrm{{pixels}} = {num_cells}$",
        ha="left",
        va="top",
        transform=axs_grid[0, 0].transAxes,
        bbox=white_transparent_box,
    )
    axs_grid[0, 0].set_ylabel(
        format_for_latex("no post processing"),
        fontsize=10,
    )
    axs_grid[1, 0].set_ylabel(
        format_for_latex("highpass filter enabled"),
        fontsize=10,
    )
    axs_grid[2, 0].set_ylabel(
        format_for_latex("highpass filter enabled") + r" $\newline$ " +
        format_for_latex("histogram equalisation enabled"),
        fontsize=10,
    )
    print("Saving figure...")
    figure_path = OUTPUT_DIR / "effect_of_streamlength.png"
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
