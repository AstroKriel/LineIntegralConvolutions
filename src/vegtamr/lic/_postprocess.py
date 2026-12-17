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
import ahe
import numpy

from numpy.typing import NDArray
from scipy import ndimage as scipy_ndimage

##
## === FILTER AND EQUALISE
##


def filter_lowpass(
    sfield: NDArray[Any],
    *,
    sigma: float = 3.0,
) -> NDArray[Any]:
    return scipy_ndimage.gaussian_filter(sfield, sigma)


def filter_highpass(
    sfield: NDArray[Any],
    *,
    sigma: float = 3.0,
) -> NDArray[Any]:
    return sfield - filter_lowpass(
        sfield=sfield,
        sigma=sigma,
    )


def equalize_histogram(
    sfield: NDArray[Any],
    *,
    num_subregions_rows: int = 9,
    num_subregions_cols: int = 9,
    max_normalized_bincount: float = 0.01,
) -> NDArray[Any]:
    return ahe.equalize_histogram(
        sfield.astype(numpy.float64),
        adaptive_strategy={
            "kind": "sliding-tile",
            "tile-size": (num_subregions_rows, num_subregions_cols),
        },
        max_normalized_bincount=max_normalized_bincount,
    )


## } MODULE
