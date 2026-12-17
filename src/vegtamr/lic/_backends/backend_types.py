## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
from enum import Enum

##
## === DATA TYPES
##


class Backends(str, Enum):
    """Ways to compute one LIC pass, each named `<how the kernel runs>-<how pixels are scheduled>`."""

    PYTHON_SERIAL = "python-serial"
    PYTHON_MULTIPROCESSING = "python-multiprocessing"
    NUMBA_SERIAL = "numba-serial"
    NUMBA_PARALLEL = "numba-parallel"
    RUST_SERIAL = "rust-serial"


##
## === RESOLVE BACKENDS
##


def resolve_backend(
    backend: str | Backends,
) -> Backends:
    """Resolve `backend` (a `Backends` member or its value) to a `Backends` member."""
    valid_values = [_backend.value for _backend in Backends]
    if backend not in valid_values:
        raise ValueError(f"`backend` must be one of {valid_values}; got `{backend}`.")
    return Backends(backend)


## } MODULE
