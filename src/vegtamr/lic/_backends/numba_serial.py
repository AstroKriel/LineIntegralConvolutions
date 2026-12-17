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
import numba
import numpy

from numpy.typing import NDArray

## local
from vegtamr.lic import _advect_streamlines

##
## === LOOP THROUGH THE DOMAIN SERIALLY
##

## numba rejects keyword-only `*,`


@numba.njit(cache=True)
def _loop_over_pixels(
    vfield: NDArray[Any],
    sfield_in: NDArray[Any],
    sfield_out: NDArray[Any],
    streamlength: int,
    use_periodic_BCs: bool,
) -> None:
    num_rows, num_cols = sfield_out.shape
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


def compute_lic_pass(
    vfield: NDArray[Any],
    *,
    sfield_in: NDArray[Any],
    streamlength: int,
    use_periodic_BCs: bool,
) -> NDArray[Any]:
    """
    Compiled counterpart to `python_serial.compute_lic_pass`; one pixel at a time. The first call per dtype compiles
    the kernel (a few seconds) and caches it on disk.
    """
    _, num_rows, num_cols = vfield.shape
    sfield_out = numpy.zeros((num_rows, num_cols), dtype=numpy.float32)
    _loop_over_pixels(
        vfield=vfield,
        sfield_in=sfield_in,
        sfield_out=sfield_out,
        streamlength=streamlength,
        use_periodic_BCs=use_periodic_BCs,
    )
    return sfield_out


## } MODULE
