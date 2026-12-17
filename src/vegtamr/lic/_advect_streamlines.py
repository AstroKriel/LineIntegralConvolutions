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

## pixel (row, col) covers [row, row + 1) x [col, col + 1) and its value sits at the centre (row + 0.5, col + 0.5);
## a streamline position is its pixel plus a fraction in [0, 1] along each axis, so crossing a face is exact
## `register_jitable` runs these interpreted from python and compiled from numba; numba rejects keyword-only `*,`


@numba_extending.register_jitable
def taper_pixel_contribution(
    streamlength: int,
    step_index: int,
) -> float:
    """Return a weight between 0 and 1 that tapers the contribution of a pixel with its distance along a streamline."""
    return 0.5 * (1 + numpy.cos(numpy.pi * step_index / streamlength))


@numba_extending.register_jitable
def wrap_or_clamp_index(
    index: int,
    num_cells: int,
    use_periodic_BCs: bool,
) -> int:
    """Map `index` into [0, `num_cells`): wrap it with periodic BCs, otherwise clamp it to the nearest edge pixel."""
    if use_periodic_BCs:
        return index % num_cells
    else:
        return min(max(index, 0), num_cells - 1)


@numba_extending.register_jitable
def interpolate_bilinear(
    vfield: NDArray[Any],
    row: float,
    col: float,
    use_periodic_BCs: bool,
) -> tuple[float, float]:
    """
    Interpolate both components of `vfield` bilinearly between pixel centres at (`row`, `col`), measured in pixels from
    the centre of pixel (0, 0).
    """
    num_rows, num_cols = vfield.shape[1], vfield.shape[2]
    row_floor = numpy.floor(row)
    col_floor = numpy.floor(col)
    weight_row_high = row - row_floor
    weight_col_high = col - col_floor
    weight_row_low = 1.0 - weight_row_high
    weight_col_low = 1.0 - weight_col_high
    row_low = wrap_or_clamp_index(
        index=int(row_floor),
        num_cells=num_rows,
        use_periodic_BCs=use_periodic_BCs,
    )
    row_high = wrap_or_clamp_index(
        index=int(row_floor) + 1,
        num_cells=num_rows,
        use_periodic_BCs=use_periodic_BCs,
    )
    col_low = wrap_or_clamp_index(
        index=int(col_floor),
        num_cells=num_cols,
        use_periodic_BCs=use_periodic_BCs,
    )
    col_high = wrap_or_clamp_index(
        index=int(col_floor) + 1,
        num_cells=num_cols,
        use_periodic_BCs=use_periodic_BCs,
    )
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
def compute_time_to_face(
    fraction: float,
    velocity: float,
) -> float:
    """Return how long a streamline at `fraction` across its pixel takes to reach the face it is moving towards."""
    if velocity > EPSILON:
        return (1.0 - fraction) / velocity
    elif velocity < -EPSILON:
        return fraction / -velocity
    else:
        return numpy.inf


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
    Trace a streamline from the centre of pixel (`start_row`, `start_col`) along `vfield`; return the tapered sum of
    `sfield_in` over the pixels it crosses and the total weight, so the caller can normalise both directions together.
    """
    weighted_sum = 0.0
    total_weight = 0.0
    num_rows, num_cols = vfield.shape[1], vfield.shape[2]
    ## signed, since the prange index arrives unsigned and steps can go negative before wrapping
    row_index = numpy.int64(start_row)
    col_index = numpy.int64(start_col)
    row_fraction = 0.5
    col_fraction = 0.5
    for step_index in range(streamlength):
        ## weight the contribution of the current pixel based on its distance from the start of the streamline
        contribution_weight = taper_pixel_contribution(
            streamlength=streamlength,
            step_index=step_index,
        )
        weighted_sum += contribution_weight * sfield_in[row_index, col_index]
        total_weight += contribution_weight
        ## bilinear interpolation (negligible performance hit compared to nearest neighbor)
        vfield_comp_col, vfield_comp_row = interpolate_bilinear(
            vfield=vfield,
            row=float(row_index) + row_fraction - 0.5,
            col=float(col_index) + col_fraction - 0.5,
            use_periodic_BCs=use_periodic_BCs,
        )
        vfield_comp_col *= direction_sign
        vfield_comp_row *= direction_sign
        ## stop if the field magnitude is zero: advection has halted
        if (abs(vfield_comp_row) < EPSILON) and (abs(vfield_comp_col) < EPSILON):
            break
        time_to_row_face = compute_time_to_face(
            fraction=row_fraction,
            velocity=vfield_comp_row,
        )
        time_to_col_face = compute_time_to_face(
            fraction=col_fraction,
            velocity=vfield_comp_col,
        )
        ## advect to the first face the streamline reaches (equivalent to a CFL condition)
        time_step = min(time_to_row_face, time_to_col_face)
        row_fraction = min(max(row_fraction + vfield_comp_row * time_step, 0.0), 1.0)
        col_fraction = min(max(col_fraction + vfield_comp_col * time_step, 0.0), 1.0)
        ## step into the neighbouring pixel across each face reached; both at a corner
        if time_to_row_face == time_step:
            if vfield_comp_row > 0.0:
                row_index += 1
                row_fraction = 0.0
            else:
                row_index -= 1
                row_fraction = 1.0
        if time_to_col_face == time_step:
            if vfield_comp_col > 0.0:
                col_index += 1
                col_fraction = 0.0
            else:
                col_index -= 1
                col_fraction = 1.0
        streamline_left_domain = not ((0 <= row_index < num_rows) and (0 <= col_index < num_cols))
        if streamline_left_domain and use_periodic_BCs:
            row_index = row_index % num_rows
            col_index = col_index % num_cols
        elif streamline_left_domain:
            break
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
