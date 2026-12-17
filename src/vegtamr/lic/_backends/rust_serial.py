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
import rlic

from numpy.typing import NDArray

##
## === CONVOLVE VIA RLIC
##


def compute_lic_pass(
    vfield: NDArray[Any],
    *,
    sfield_in: NDArray[Any],
    streamlength: int,
    use_periodic_BCs: bool,
) -> NDArray[Any]:
    """
    Perform one LIC pass via the pre-compiled Rust library `rLIC`: https://github.com/neutrinoceros/rLIC

    `rLIC` returns a weighted sum rather than a weighted mean, so the output is normalised by its peak magnitude.
    """
    kernel = 0.5 * (
        1 + numpy.cos(
            numpy.pi * numpy.arange(1 - streamlength, streamlength) / streamlength,
            dtype=vfield.dtype,
        )
    )
    if use_periodic_BCs:
        boundaries = "periodic"
    else:
        boundaries = "closed"
    sfield_out = rlic.convolve(
        sfield_in,
        vfield[0],
        vfield[1],
        kernel=kernel,
        boundaries=boundaries,
        iterations=1,
    )
    sfield_out /= numpy.max(numpy.abs(sfield_out))
    return sfield_out


## } MODULE
