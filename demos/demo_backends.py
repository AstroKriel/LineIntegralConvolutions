## { SCRIPT

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.
"""
Time one LIC pass with each backend, on a small grid.

Run it with `uv run demos/demo_backends.py`; it prints the times, and saves nothing.
"""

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
NUM_CELLS = 128
## each backend runs once on a grid this small before timing, so the numba timings leave out the one-off compile
NUM_WARMUP_CELLS = 8

##
## === PROGRAM MAIN
##


def main() -> None:
    vfield_config = vfields.generate_swirls_vfield(num_cells=NUM_CELLS)
    warmup_vfield_config = vfields.generate_swirls_vfield(num_cells=NUM_WARMUP_CELLS)
    print(f"Timing one LIC pass on a {NUM_CELLS}x{NUM_CELLS} grid with each backend...")
    for backend in lic.Backends:
        lic.compute_lic(
            vfield=warmup_vfield_config.vfield,
            streamlength=warmup_vfield_config.streamlength,
            backend=backend,
        )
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
