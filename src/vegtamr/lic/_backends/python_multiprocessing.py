## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
import functools
import multiprocessing

from multiprocessing import shared_memory

## third-party
import numpy

## local
from vegtamr.lic import _advect_streamlines

##
## === LOOP THROUGH THE DOMAIN IN PARALLEL
##


def _process_row(
    row_index: int,
    *,
    vfield_shared_memory_name: str,
    vfield_shape: tuple[int, ...],
    vfield_dtype: numpy.dtype,
    sfield_shared_memory_name: str,
    sfield_shape: tuple[int, ...],
    sfield_dtype: numpy.dtype,
    streamlength: int,
    use_periodic_BCs: bool,
) -> tuple[int, numpy.ndarray]:
    vfield_shared_memory = shared_memory.SharedMemory(name=vfield_shared_memory_name)
    vfield = numpy.ndarray(
        vfield_shape,
        dtype=vfield_dtype,
        buffer=vfield_shared_memory.buf,
    )
    sfield_shared_memory = shared_memory.SharedMemory(name=sfield_shared_memory_name)
    sfield_in = numpy.ndarray(
        sfield_shape,
        dtype=sfield_dtype,
        buffer=sfield_shared_memory.buf,
    )
    _, num_cols = vfield_shape[1], vfield_shape[2]
    row_sfield = numpy.zeros(num_cols, dtype=numpy.float32)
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
            row_sfield[col_index] = total_sum / total_weight
        else:
            row_sfield[col_index] = 0.0
    vfield_shared_memory.close()
    sfield_shared_memory.close()
    return row_index, row_sfield


def compute_lic_pass(
    vfield: numpy.ndarray,
    *,
    sfield_in: numpy.ndarray,
    streamlength: int,
    use_periodic_BCs: bool,
) -> numpy.ndarray:
    """Row-parallel counterpart to `python_serial.compute_lic_pass`; interpreted, rows spread over a process pool."""
    _, num_rows, num_cols = vfield.shape
    sfield_out = numpy.zeros((num_rows, num_cols), dtype=numpy.float32)
    vfield_shared_memory = shared_memory.SharedMemory(
        create=True,
        size=vfield.nbytes,
    )
    vfield_shared_array = numpy.ndarray(
        vfield.shape,
        dtype=vfield.dtype,
        buffer=vfield_shared_memory.buf,
    )
    numpy.copyto(vfield_shared_array, vfield)
    sfield_shared_memory = shared_memory.SharedMemory(
        create=True,
        size=sfield_in.nbytes,
    )
    sfield_shared_array = numpy.ndarray(
        sfield_in.shape,
        dtype=sfield_in.dtype,
        buffer=sfield_shared_memory.buf,
    )
    numpy.copyto(sfield_shared_array, sfield_in)
    try:
        process_row_fn = functools.partial(
            _process_row,
            vfield_shared_memory_name=vfield_shared_memory.name,
            vfield_shape=vfield.shape,
            vfield_dtype=vfield.dtype,
            sfield_shared_memory_name=sfield_shared_memory.name,
            sfield_shape=sfield_in.shape,
            sfield_dtype=sfield_in.dtype,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
        with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
            chunk_size = max(1, num_rows // (multiprocessing.cpu_count() * 8))
            processed_rows = pool.map(process_row_fn, range(num_rows), chunksize=chunk_size)
            for row_index, row_sfield in processed_rows:
                sfield_out[row_index] = row_sfield
    finally:
        ## ensure cleanup even if errors occur
        vfield_shared_memory.close()
        vfield_shared_memory.unlink()
        sfield_shared_memory.close()
        sfield_shared_memory.unlink()
    return sfield_out


## } MODULE
