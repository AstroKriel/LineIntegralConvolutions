## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import matplotlib
import numpy

from matplotlib import axes as mpl_axes
from matplotlib import cm as mpl_cm
from matplotlib import colorbar as mpl_colorbar
from matplotlib import colors as mpl_colors
from matplotlib import image as mpl_image
from numpy.typing import NDArray

##
## === HELPER FUNCTIONS
##


def _subset_cmap(
    *,
    cmap_name: str,
    cmap_range: tuple[float, float],
) -> mpl_colors.Colormap:
    base_cmap = matplotlib.colormaps[cmap_name]
    sampled_colors = base_cmap(
        numpy.linspace(
            cmap_range[0],
            cmap_range[1],
            256,
        ),
    )
    return mpl_colors.LinearSegmentedColormap.from_list(f"{cmap_name}_subset", sampled_colors, N=256)


def plot_lic(
    ax: mpl_axes.Axes,
    *,
    sfield: NDArray[Any],
    vfield: NDArray[Any],
    cmap_name: str = "pink",
    cmap_range: tuple[float, float] | None = None,
    bounds_rows: tuple[float, float] | None = None,
    bounds_cols: tuple[float, float] | None = None,
    overlay_streamlines: bool = False,
    streamline_colour: str = "royalblue",
    streamline_alpha: float = 0.5,
) -> mpl_image.AxesImage:
    """Plot an already-computed LIC image `sfield`, optionally overlaid with streamlines from `vfield`."""
    if bounds_rows is None:
        bounds_rows = (0.0, sfield.shape[0])
    if bounds_cols is None:
        bounds_cols = (0.0, sfield.shape[1])
    if cmap_range is None:
        cmap = cmap_name
    else:
        cmap = _subset_cmap(
            cmap_name=cmap_name,
            cmap_range=cmap_range,
        )
    lic_image = ax.imshow(
        sfield,
        cmap=cmap,
        origin="lower",
        extent=(
            bounds_cols[0],
            bounds_cols[1],
            bounds_rows[0],
            bounds_rows[1],
        ),
    )
    if overlay_streamlines:
        coords_row = numpy.linspace(bounds_rows[0], bounds_rows[1], sfield.shape[0])
        coords_col = numpy.linspace(bounds_cols[0], bounds_cols[1], sfield.shape[1])
        grid_x, grid_y = numpy.meshgrid(coords_col, coords_row, indexing="xy")
        ax.streamplot(
            grid_x,
            grid_y,
            vfield[0],
            vfield[1],
            color=mpl_colors.to_rgba(streamline_colour, alpha=streamline_alpha),
            arrowstyle="->",
            linewidth=1.5,
            density=0.5,
            arrowsize=1.0,
            broken_streamlines=False,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(bounds_cols)
    ax.set_ylim(bounds_rows)
    return lic_image


def add_colorbar(
    ax: mpl_axes.Axes,
    *,
    mappable: mpl_cm.ScalarMappable,
    label: str | None = None,
    label_size: float = 10,
    colorbar_thickness: float = 0.1,
    colorbar_padding: float = 0.02,
) -> mpl_colorbar.Colorbar:
    figure = ax.figure
    box = ax.get_position()
    colorbar_bounds = (
        box.x1 + colorbar_padding,
        box.y0,
        box.width * colorbar_thickness,
        box.height,
    )
    colorbar_ax = figure.add_axes(colorbar_bounds)
    colorbar = figure.colorbar(
        mappable=mappable,
        cax=colorbar_ax,
        orientation="vertical",
    )
    if label is not None:
        colorbar.set_label(
            label,
            fontsize=label_size,
            rotation=-90,
            va="bottom",
            ha="center",
        )
    colorbar.ax.yaxis.set_ticks_position("right")
    return colorbar


## } MODULE
