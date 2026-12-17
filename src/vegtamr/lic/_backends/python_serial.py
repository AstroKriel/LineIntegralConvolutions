## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from vegtamr.lic import _advect_streamlines

##
## === LOOP THROUGH THE DOMAIN SERIALLY
##


def compute_lic_pass(
    vfield: numpy.ndarray,
    *,
    sfield_in: numpy.ndarray,
    streamlength: int,
    use_periodic_BCs: bool,
) -> numpy.ndarray:
    """
    Perform one Line Integral Convolution (LIC) pass over the entire domain by tracing streamlines from each pixel in
    both forward and backward directions along the vector field; interpreted, one pixel at a time.
    """
    _, num_rows, num_cols = vfield.shape
    sfield_out = numpy.zeros((num_rows, num_cols), dtype=numpy.float32)
    for row_index in range(num_rows):
        for col_index in range(num_cols):
            forward_sum, forward_total = _advect_streamlines.advect_streamline(
                vfield=vfield,
                sfield_in=sfield_in,
                start_row=row_index,
                start_col=col_index,
                direction_sign=+1,
                streamlength=streamlength,
                use_periodic_BCs=use_periodic_BCs,
            )
            backward_sum, backward_total = _advect_streamlines.advect_streamline(
                vfield=vfield,
                sfield_in=sfield_in,
                start_row=row_index,
                start_col=col_index,
                direction_sign=-1,
                streamlength=streamlength,
                use_periodic_BCs=use_periodic_BCs,
            )
            total_sum = forward_sum + backward_sum
            total_weight = forward_total + backward_total
            if total_weight > 0.0:
                sfield_out[row_index, col_index] = total_sum / total_weight
            else:
                sfield_out[row_index, col_index] = 0.0
    return sfield_out


## } MODULE
