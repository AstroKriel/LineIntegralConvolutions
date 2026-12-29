## { MODULE

## This file is part of the "vegtamr" project.
## Copyright (c) 2025 Neco Kriel.
## Licensed under the MIT License. See LICENSE for details.

##
## === DEPENDENCIES
##

## stdlib
import typing

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from vegtamr.lic import _postprocess
from vegtamr.lic._backends import (
    backend_types,
    numba_parallel,
    numba_serial,
    python_multiprocessing,
    python_serial,
    rust_serial,
)

##
## === TYPE ALIASES
##

## how the grid axes of an array are ordered: "ij" is [row, col] and "xy" is [x, y], where x runs along columns
DataFormat: typing.TypeAlias = typing.Literal["ij", "xy"]

##
## === SHARED STEPS
##


def _ensure_valid_lic_inputs(
    *,
    vfield: NDArray[Any],
    sfield_in: NDArray[Any] | None,
    streamlength: int | None,
    data_format: DataFormat,
) -> None:
    valid_data_formats = typing.get_args(DataFormat)
    if data_format not in valid_data_formats:
        raise ValueError(f"`data_format` must be one of {list(valid_data_formats)}; got `{data_format}`.")
    if vfield.ndim != 3:
        raise ValueError(f"`vfield` must have 3 dimensions; got `{vfield.ndim}`.")
    num_vcomps = vfield.shape[0]
    grid_shape = vfield.shape[1:]
    if num_vcomps != 2:
        raise ValueError(f"`vfield` must have 2 components (in the first dimension); got `{num_vcomps}`.")
    vfield_is_finite = numpy.isfinite(vfield)
    if not vfield_is_finite.all():
        num_non_finite = int(vfield.size - numpy.count_nonzero(vfield_is_finite))
        first_non_finite_index = tuple(int(_index) for _index in numpy.argwhere(~vfield_is_finite)[0])
        raise ValueError(
            f"`vfield` must be finite; got {num_non_finite} inf or NaN value(s), the first at index "
            f"`{first_non_finite_index}`. Replace them first, e.g. with `numpy.nan_to_num`.",
        )
    if (sfield_in is not None) and (sfield_in.shape != grid_shape):
        raise ValueError(
            f"`sfield_in` must have shape `{grid_shape}`; got `{sfield_in.shape}`.",
        )
    if (streamlength is not None) and (not isinstance(streamlength, int)):
        raise TypeError(f"`streamlength` must be an int; got `{type(streamlength).__name__}`.")


def _swap_grid_axes(
    farray: NDArray[Any],
) -> NDArray[Any]:
    """Swap the last two axes, which turns [x, y] into [row, col] and back; the vector components keep their order."""
    swapped_farray = numpy.swapaxes(farray, -2, -1)
    return numpy.ascontiguousarray(swapped_farray)


def _normalise_vfield(
    *,
    vfield: NDArray[Any],
) -> NDArray[Any]:
    """Scale `vfield` to a peak magnitude of 1, so the stall threshold in the kernel holds for any field units."""
    peak_magnitude = numpy.max(
        numpy.hypot(
            vfield[0],
            vfield[1],
        ),
    )
    if peak_magnitude > 0.0:
        return vfield / peak_magnitude
    else:
        return vfield


def _create_seed_sfield(
    *,
    vfield: NDArray[Any],
    seed_sfield: int | None,
    seed_smoothing_sigma: float | None,
) -> NDArray[Any]:
    shape = vfield.shape[1:]
    if seed_sfield is not None:
        numpy.random.seed(seed_sfield)
    sfield_in = numpy.random.rand(*shape).astype(vfield.dtype)
    if seed_smoothing_sigma is None:
        seed_smoothing_sigma = float(min(shape)) / 333
    if seed_smoothing_sigma > 0.0:
        smoothed_sfield = _postprocess.filter_lowpass(
            sfield=sfield_in,
            sigma=seed_smoothing_sigma,
        )
        sfield_in = smoothed_sfield.astype(vfield.dtype)
    return sfield_in


def _compute_lic_pass(
    *,
    backend: backend_types.Backends,
    vfield: NDArray[Any],
    sfield_in: NDArray[Any],
    streamlength: int,
    use_periodic_BCs: bool,
) -> NDArray[Any]:
    if backend is backend_types.Backends.PYTHON_SERIAL:
        return python_serial.compute_lic_pass(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    elif backend is backend_types.Backends.PYTHON_MULTIPROCESSING:
        return python_multiprocessing.compute_lic_pass(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    elif backend is backend_types.Backends.NUMBA_SERIAL:
        return numba_serial.compute_lic_pass(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    elif backend is backend_types.Backends.NUMBA_PARALLEL:
        return numba_parallel.compute_lic_pass(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    elif backend is backend_types.Backends.RUST_SERIAL:
        return rust_serial.compute_lic_pass(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    else:
        raise ValueError(f"no LIC pass is wired up for the `{backend.value}` backend.")


##
## === PERFORM LIC ON ITS OWN
##


def compute_lic(
    vfield: NDArray[Any],
    sfield_in: NDArray[Any] | None = None,
    streamlength: int | None = None,
    *,
    seed_sfield: int | None = 42,
    seed_smoothing_sigma: float | None = None,
    use_periodic_BCs: bool = True,
    data_format: DataFormat = "ij",
    backend: str | backend_types.Backends = backend_types.Backends.NUMBA_PARALLEL,
) -> NDArray[Any]:
    """
    Compute one Line Integral Convolution (LIC) pass for `vfield`.

    `streamlength` should be close to the correlation length of `vfield` for the best results; defaults to 1/4 of the smallest domain dimension.

    Parameters
    ---
    - `vfield`:
        3D array with shape `(2, num_rows, num_cols)`; the first axis holds the vector components. Provide a 2D slice for 3D fields.
    - `sfield_in`:
        2D scalar field with shape `(num_rows, num_cols)` to seed the LIC; a random field is generated if `None`.
    - `seed_smoothing_sigma`:
        widens the correlation length of the generated seed field (only used if `sfield_in` is `None`);
        defaults to 1/333 of the smallest domain dimension.
    - `data_format`:
        order of the grid axes in `vfield`, `sfield_in`, and the result. `"ij"` is [row, col], where rows run along y and
        columns along x; `"xy"` is [x, y], so the shapes become `(2, num_cols, num_rows)` and `(num_cols, num_rows)`. The
        vector components are ordered (x, y) either way. NumPy names these the other way around: `numpy.meshgrid` with
        `indexing="ij"` gives arrays indexed [x, y].
    - `backend`:
        a `Backends` member or its value; see `Backends` for the options.
    """
    _ensure_valid_lic_inputs(
        vfield=vfield,
        sfield_in=sfield_in,
        streamlength=streamlength,
        data_format=data_format,
    )
    resolved_backend = backend_types.resolve_backend(backend)
    if data_format == "xy":
        vfield = _swap_grid_axes(vfield)
        if sfield_in is not None:
            sfield_in = _swap_grid_axes(sfield_in)
    if sfield_in is None:
        sfield_in = _create_seed_sfield(
            vfield=vfield,
            seed_sfield=seed_sfield,
            seed_smoothing_sigma=seed_smoothing_sigma,
        )
    if streamlength is None:
        streamlength = int(min(vfield.shape[1:]) // 4)
    normalised_vfield = _normalise_vfield(vfield=vfield)
    sfield = _compute_lic_pass(
        backend=resolved_backend,
        vfield=normalised_vfield,
        sfield_in=sfield_in,
        streamlength=streamlength,
        use_periodic_BCs=use_periodic_BCs,
    )
    if data_format == "xy":
        return _swap_grid_axes(sfield)
    else:
        return sfield


##
## === PERFORM LIC + POSTPROCESSING
##


def compute_lic_with_postprocessing(
    vfield: NDArray[Any],
    sfield_in: NDArray[Any] | None = None,
    streamlength: int | None = None,
    *,
    seed_sfield: int | None = 42,
    seed_smoothing_sigma: float | None = None,
    use_periodic_BCs: bool = True,
    data_format: DataFormat = "ij",
    num_lic_passes: int = 2,
    use_filter: bool = True,
    filter_sigma: float = 3.0,
    use_equalize: bool = True,
    backend: str | backend_types.Backends = backend_types.Backends.NUMBA_PARALLEL,
    verbose: bool = True,
) -> NDArray[Any]:
    """
    Compute LIC for `vfield` over `num_lic_passes` passes, with optional high-pass filtering and histogram equalisation.

    Parameters
    ---
    - `vfield`:
        3D array with shape `(2, num_rows, num_cols)`; provide a 2D slice for 3D fields.
    - `sfield_in`:
        2D scalar field with shape `(num_rows, num_cols)` to seed the LIC; a random field is generated if `None`.
    - `seed_smoothing_sigma`:
        widens the correlation length of the generated seed field (only used if `sfield_in` is `None`);
        defaults to 1/333 of the smallest domain dimension.
    - `num_lic_passes`:
        each pass convolves the output of the previous one, like repeated strokes of a brush.
    - `data_format`:
        order of the grid axes in `vfield`, `sfield_in`, and the result. `"ij"` is [row, col], where rows run along y and
        columns along x; `"xy"` is [x, y], so the shapes become `(2, num_cols, num_rows)` and `(num_cols, num_rows)`. The
        vector components are ordered (x, y) either way. NumPy names these the other way around: `numpy.meshgrid` with
        `indexing="ij"` gives arrays indexed [x, y].
    - `backend`:
        a `Backends` member or its value; see `Backends` for the options.
    """
    _ensure_valid_lic_inputs(
        vfield=vfield,
        sfield_in=sfield_in,
        streamlength=streamlength,
        data_format=data_format,
    )
    resolved_backend = backend_types.resolve_backend(backend)
    if data_format == "xy":
        vfield = _swap_grid_axes(vfield)
        if sfield_in is not None:
            sfield_in = _swap_grid_axes(sfield_in)
    if sfield_in is None:
        sfield_in = _create_seed_sfield(
            vfield=vfield,
            seed_sfield=seed_sfield,
            seed_smoothing_sigma=seed_smoothing_sigma,
        )
    if streamlength is None:
        streamlength = int(min(vfield.shape[1:]) // 4)
    elif streamlength < 5:
        raise ValueError(f"`streamlength` must be at least 5 pixels; got `{streamlength}`.")
    if verbose:
        print(f"Computing the LIC with the `{resolved_backend.value}` backend.")
    normalised_vfield = _normalise_vfield(vfield=vfield)
    sfield = sfield_in
    for _ in range(num_lic_passes):
        sfield = _compute_lic_pass(
            backend=resolved_backend,
            vfield=normalised_vfield,
            sfield_in=sfield,
            streamlength=streamlength,
            use_periodic_BCs=use_periodic_BCs,
        )
    if use_filter:
        sfield = _postprocess.filter_highpass(
            sfield=sfield,
            sigma=filter_sigma,
        )
    if use_equalize:
        sfield = _postprocess.equalize_histogram(sfield)
    if data_format == "xy":
        return _swap_grid_axes(sfield)
    else:
        return sfield


## } MODULE
