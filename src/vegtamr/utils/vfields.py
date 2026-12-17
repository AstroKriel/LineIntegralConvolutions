## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class VectorFieldConfig:
    name: str
    vfield: NDArray[Any]
    streamlength: int
    num_rows: int
    num_cols: int
    bounds_rows: tuple[float, float]
    bounds_cols: tuple[float, float]


##
## === EXAMPLE VECTOR FIELDS
##


def generate_lotka_volterra_vfield(
    num_cells: int,
) -> VectorFieldConfig:
    bounds_rows = (-3, 12)
    bounds_cols = (-5, 10)
    coords_row = numpy.linspace(bounds_rows[0], bounds_rows[1], num_cells)
    coords_col = numpy.linspace(bounds_cols[0], bounds_cols[1], num_cells)
    grid_x, grid_y = numpy.meshgrid(coords_col, coords_row, indexing="xy")
    x_capacity = 8
    y_growth = 3
    y_decay = 2
    vcomp_cols = grid_x * (1 - grid_x / x_capacity) - grid_y * grid_x / (1 + grid_x)
    vcomp_rows = y_growth * grid_y * grid_x / (1 + grid_x) - y_decay * grid_y
    vfield = numpy.array([vcomp_cols, vcomp_rows])
    return VectorFieldConfig(
        name="lotka_volterra",
        vfield=vfield,
        streamlength=num_cells // 4,
        num_rows=num_cells,
        num_cols=num_cells,
        bounds_rows=bounds_rows,
        bounds_cols=bounds_cols,
    )


def generate_flowers_vfield(
    num_cells: int,
) -> VectorFieldConfig:
    bounds_rows = (-10, 10)
    bounds_cols = (-10, 10)
    coords_row = numpy.linspace(bounds_rows[0], bounds_rows[1], num_cells)
    coords_col = numpy.linspace(bounds_cols[0], bounds_cols[1], num_cells)
    grid_x, grid_y = numpy.meshgrid(coords_col, coords_row, indexing="xy")
    vcomp_cols = numpy.cos(0.5 * grid_x)
    vcomp_rows = numpy.cos(0.5 * grid_y)
    vfield = numpy.array([vcomp_cols, vcomp_rows])
    return VectorFieldConfig(
        name="flowers",
        vfield=vfield,
        streamlength=num_cells // 4,
        num_rows=num_cells,
        num_cols=num_cells,
        bounds_rows=bounds_rows,
        bounds_cols=bounds_cols,
    )


def generate_swirls_vfield(
    num_cells: int,
    *,
    num_swirls: float = 1,
) -> VectorFieldConfig:
    bounds_rows = (-10, 10)
    bounds_cols = (-10, 10)
    coords_row = numpy.linspace(bounds_rows[0], bounds_rows[1], num_cells)
    coords_col = numpy.linspace(bounds_cols[0], bounds_cols[1], num_cells)
    grid_x, grid_y = numpy.meshgrid(coords_col, coords_row, indexing="xy")
    vcomp_cols = numpy.sin(num_swirls * (grid_y + grid_x) / (2 * numpy.pi))
    vcomp_rows = numpy.cos(num_swirls * (grid_x - grid_y) / (2 * numpy.pi))
    vfield = numpy.array([vcomp_cols, vcomp_rows])
    return VectorFieldConfig(
        name="swirls",
        vfield=vfield,
        streamlength=int(num_cells // (4 * num_swirls)),
        num_rows=num_cells,
        num_cols=num_cells,
        bounds_rows=bounds_rows,
        bounds_cols=bounds_cols,
    )


def generate_orszag_tang_vfield(
    num_cells: int,
) -> VectorFieldConfig:
    bounds_rows = (0.0, 2 * numpy.pi)
    bounds_cols = (0.0, 2 * numpy.pi)
    coords_row = numpy.linspace(bounds_rows[0], bounds_rows[1], num_cells)
    coords_col = numpy.linspace(bounds_cols[0], bounds_cols[1], num_cells)
    grid_x, grid_y = numpy.meshgrid(coords_col, coords_row, indexing="xy")
    vcomp_cols = -numpy.sin(grid_y)
    vcomp_rows = numpy.sin(grid_x)
    vfield = numpy.array([vcomp_cols, vcomp_rows])
    return VectorFieldConfig(
        name="orszag_tang",
        vfield=vfield,
        streamlength=num_cells // 4,
        num_rows=num_cells,
        num_cols=num_cells,
        bounds_rows=bounds_rows,
        bounds_cols=bounds_cols,
    )


## } MODULE
