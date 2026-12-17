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
import numpy

from numba import extending as numba_extending
from numpy.typing import NDArray

##
## === CONSTANTS
##

## a vector component smaller than this in magnitude counts as zero; `vfield` arrives scaled to a peak magnitude of 1
EPSILON = 1e-12

##
## === LIC IMPLEMENTATION
##

## `register_jitable` runs these interpreted from python and compiled from numba; numba rejects keyword-only `*,`


@numba_extending.register_jitable
def taper_pixel_contribution(
    streamlength: int,
    step_index: int,
) -> float:
    """Return a weight between 0 and 1 that tapers the contribution of a pixel with its distance along a streamline."""
    return 0.5 * (1 + numpy.cos(numpy.pi * step_index / streamlength))


@numba_extending.register_jitable
def interpolate_bilinear(
    vfield: NDArray[Any],
    row: float,
    col: float,
) -> tuple[float, float]:
    """Interpolate both components of `vfield` bilinearly at the non-integer position (`row`, `col`)."""
    row_low = int(numpy.floor(row))
    col_low = int(numpy.floor(col))
    row_high = min(row_low + 1, vfield.shape[1] - 1)
    col_high = min(col_low + 1, vfield.shape[2] - 1)
    ## weight based on distance from the pixel edge
    weight_row_high = row - row_low
    weight_col_high = col - col_low
    weight_row_low = 1 - weight_row_high
    weight_col_low = 1 - weight_col_high
    interpolated_vfield_comp_col = (
        vfield[0, row_low, col_low] * weight_row_low * weight_col_low +
        vfield[0, row_low, col_high] * weight_row_low * weight_col_high +
        vfield[0, row_high, col_low] * weight_row_high * weight_col_low +
        vfield[0, row_high, col_high] * weight_row_high * weight_col_high
    )
    interpolated_vfield_comp_row = (
        vfield[1, row_low, col_low] * weight_row_low * weight_col_low +
        vfield[1, row_low, col_high] * weight_row_low * weight_col_high +
        vfield[1, row_high, col_low] * weight_row_high * weight_col_low +
        vfield[1, row_high, col_high] * weight_row_high * weight_col_high
    )
    ## remember (x,y) -> (col, row)
    return interpolated_vfield_comp_col, interpolated_vfield_comp_row


@numba_extending.register_jitable
def advect_streamline(
    vfield: NDArray[Any],
    sfield_in: NDArray[Any],
    start_row: int,
    start_col: int,
    direction_sign: int,
    streamlength: int,
    use_periodic_BCs: bool,
) -> tuple[float, float]:
    """
    Trace a streamline from the pixel (`start_row`, `start_col`) along `vfield`; return the tapered sum of `sfield_in`
    along it and the total weight, so the caller can normalise both directions together.
    """
    weighted_sum = 0.0
    total_weight = 0.0
    row_float = float(start_row)
    col_float = float(start_col)
    num_rows, num_cols = vfield.shape[1], vfield.shape[2]
    for step_index in range(streamlength):
        row_int = int(numpy.floor(row_float))
        col_int = int(numpy.floor(col_float))
        ## bilinear interpolation (negligible performance hit compared to nearest neighbor)
        vfield_comp_col, vfield_comp_row = interpolate_bilinear(
            vfield=vfield,
            row=row_float,
            col=col_float,
        )
        vfield_comp_col *= direction_sign
        vfield_comp_row *= direction_sign
        ## skip if the field magnitude is zero: advection has halted
        if (abs(vfield_comp_row) < EPSILON) and (abs(vfield_comp_col) < EPSILON):
            break
        ## compute how long the streamline advects before it leaves the current cell region (divided by cell-centers)
        if vfield_comp_row > EPSILON:
            delta_time_row = (numpy.floor(row_float) + 1 - row_float) / vfield_comp_row
        elif vfield_comp_row < -EPSILON:
            delta_time_row = (numpy.ceil(row_float) - 1 - row_float) / vfield_comp_row
        else:
            delta_time_row = numpy.inf
        if vfield_comp_col > EPSILON:
            delta_time_col = (numpy.floor(col_float) + 1 - col_float) / vfield_comp_col
        elif vfield_comp_col < -EPSILON:
            delta_time_col = (numpy.ceil(col_float) - 1 - col_float) / vfield_comp_col
        else:
            delta_time_col = numpy.inf
        ## equivalent to a CFL condition
        time_step = min(delta_time_col, delta_time_row)
        ## advect the streamline to the next cell region
        col_float += vfield_comp_col * time_step
        row_float += vfield_comp_row * time_step
        if use_periodic_BCs:
            row_float = (row_float + num_rows) % num_rows
            col_float = (col_float + num_cols) % num_cols
        ## open boundaries: terminate if streamline leaves the domain
        elif not ((0 <= row_float < num_rows) and (0 <= col_float < num_cols)):
            break
        ## weight the contribution of the current pixel based on its distance from the start of the streamline
        contribution_weight = taper_pixel_contribution(
            streamlength=streamlength,
            step_index=step_index,
        )
        weighted_sum += contribution_weight * sfield_in[row_int, col_int]
        total_weight += contribution_weight
    return weighted_sum, total_weight


@numba_extending.register_jitable
def compute_pixel_intensity(
    vfield: NDArray[Any],
    sfield_in: NDArray[Any],
    row_index: int,
    col_index: int,
    streamlength: int,
    use_periodic_BCs: bool,
) -> float:
    """Return the LIC intensity at pixel (`row_index`, `col_index`): the tapered mean of `sfield_in` along both directions."""
    forward_sum, forward_weight = advect_streamline(
        vfield=vfield,
        sfield_in=sfield_in,
        start_row=row_index,
        start_col=col_index,
        direction_sign=+1,
        streamlength=streamlength,
        use_periodic_BCs=use_periodic_BCs,
    )
    backward_sum, backward_weight = advect_streamline(
        vfield=vfield,
        sfield_in=sfield_in,
        start_row=row_index,
        start_col=col_index,
        direction_sign=-1,
        streamlength=streamlength,
        use_periodic_BCs=use_periodic_BCs,
    )
    total_sum = forward_sum + backward_sum
    total_weight = forward_weight + backward_weight
    if total_weight > 0.0:
        return total_sum / total_weight
    else:
        return 0.0


## } MODULE
