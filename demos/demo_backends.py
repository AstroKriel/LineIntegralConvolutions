## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
import time

## local
from vegtamr import lic
from vegtamr.utils import vfields

##
## === CONSTANTS
##

## kept small, since the serial python backend takes several seconds even here
## the first run also times the one-off compile of the numba backends; later runs load it from the cache
NUM_CELLS = 128

##
## === PROGRAM MAIN
##


def main() -> None:
    vfield_config = vfields.generate_swirls_vfield(num_cells=NUM_CELLS)
    print(f"Timing one LIC pass on a {NUM_CELLS}x{NUM_CELLS} grid with each backend...")
    for backend in lic.Backends:
        start_time = time.perf_counter()
        lic.compute_lic(
            vfield=vfield_config.vfield,
            streamlength=vfield_config.streamlength,
            backend=backend,
        )
        elapsed_time = time.perf_counter() - start_time
        print(f"{backend.value:<24} {elapsed_time:8.3f} s")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
