## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot

## local
from vegtamr import lic
from vegtamr.utils import vfields, plots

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
    print("Running demo script...")
    num_cells = 500
    vfield_config = vfields.vfield_swirls(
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
    fig, axs_grid = mpl_plot.subplots(
        nrows=3,
        ncols=num_cols,
        figsize=(num_cols * axis_length, 3 * axis_length),
    )
    fig.subplots_adjust(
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
                backend="rust-serial",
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
                    label = format_for_latex("a diverging") + "\n" + format_for_latex("cmap works best")
                else:
                    label = format_for_latex("a dark skewed sequential") + "\n" + format_for_latex("cmap works best")
                plots.add_cbar(
                    ax=ax,
                    mappable=lic_image,
                    label=label,
                )
    for col_index, streamlength in enumerate(streamlengths):
        axs_grid[0, col_index].set_title(
            rf"$L_\mathrm{{stream}} = {int(streamlength)} \;\mathrm{{pixels}}$",
            fontsize=10,
        )
    white_transparent_box = dict(
        facecolor="white",
        edgecolor="white",
        boxstyle="round,pad=0.3",
        alpha=0.75,
    )
    axs_grid[0, 0].text(
        0.05,
        0.95,
        r"$N_\mathrm{pixels} = %d$" % num_cells,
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
    script_dir = Path(__file__).parent
    fig_path = script_dir / "effect_of_streamlength.png"
    fig.savefig(
        fig_path,
        dpi=300,
        bbox_inches="tight",
    )
    mpl_plot.close(fig)
    print("Saved:", fig_path)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
