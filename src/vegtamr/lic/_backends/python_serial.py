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

from numpy.typing import NDArray

## local
from vegtamr.lic import _advect_streamlines

##
## === LOOP THROUGH THE DOMAIN SERIALLY
##


def compute_lic_pass(
    vfield: NDArray[Any],
    *,
    sfield_in: NDArray[Any],
    streamlength: int,
    use_periodic_BCs: bool,
) -> NDArray[Any]:
    """
    Perform one Line Integral Convolution (LIC) pass over the entire domain by tracing streamlines from each pixel in
    both forward and backward directions along the vector field; interpreted, one pixel at a time.
    """
    _, num_rows, num_cols = vfield.shape
    sfield_out = numpy.zeros((num_rows, num_cols), dtype=numpy.float32)
    for row_index in range(num_rows):
        for col_index in range(num_cols):
            sfield_out[row_index, col_index] = _advect_streamlines.compute_pixel_intensity(
                vfield=vfield,
                sfield_in=sfield_in,
                row_index=row_index,
                col_index=col_index,
                streamlength=streamlength,
                use_periodic_BCs=use_periodic_BCs,
            )
    return sfield_out


## } MODULE
