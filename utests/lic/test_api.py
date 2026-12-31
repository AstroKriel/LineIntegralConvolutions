## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from vegtamr import lic

##
## === CONSTANTS
##

NUM_CELLS = 32
STREAMLENGTH = 8
## every backend that runs the shared streamline kernel
KERNEL_BACKENDS = [
    lic.Backends.PYTHON_SERIAL,
    lic.Backends.PYTHON_MULTIPROCESSING,
    lic.Backends.NUMBA_SERIAL,
    lic.Backends.NUMBA_PARALLEL,
]

##
## === HELPER FUNCTIONS
##


def create_vfield(
    *,
    dtype: type,
) -> NDArray[Any]:
    """Return a smooth periodic field with saddles and o-points, so streamlines curve in every direction."""
    coords = numpy.linspace(0.0, 2 * numpy.pi, NUM_CELLS, endpoint=False)
    x_grid, y_grid = numpy.meshgrid(coords, coords, indexing="xy")
    vfield = numpy.stack(
        [
            numpy.sin(y_grid) + 0.5 * numpy.cos(3 * x_grid),
            numpy.sin(x_grid) - 0.3 * numpy.cos(2 * y_grid),
        ],
    )
    return vfield.astype(dtype)


def create_sfield(
    *,
    dtype: type,
) -> NDArray[Any]:
    return numpy.random.default_rng(0).random((NUM_CELLS, NUM_CELLS)).astype(dtype)


##
## === TEST SUITES
##


class TestComputeLic_BackendAgreement(unittest.TestCase):

    def test_kernel_backends_are_bit_identical(
        self,
    ):
        for dtype in (numpy.float32, numpy.float64):
            for use_periodic_BCs in (True, False):
                with self.subTest(
                        dtype=dtype.__name__,
                        use_periodic_BCs=use_periodic_BCs,
                ):
                    sfields = [
                        lic.compute_lic(
                            vfield=create_vfield(dtype=dtype),
                            sfield_in=create_sfield(dtype=dtype),
                            streamlength=STREAMLENGTH,
                            use_periodic_BCs=use_periodic_BCs,
                            backend=_backend,
                        ) for _backend in KERNEL_BACKENDS
                    ]
                    for backend, sfield in zip(KERNEL_BACKENDS[1:], sfields[1:]):
                        numpy.testing.assert_array_equal(
                            sfield,
                            sfields[0],
                            err_msg=f"`{backend.value}` differs from `{KERNEL_BACKENDS[0].value}`",
                        )

    def test_rust_returns_finite_float_field(
        self,
    ):
        sfield = lic.compute_lic(
            vfield=create_vfield(dtype=numpy.float32),
            sfield_in=create_sfield(dtype=numpy.float32),
            streamlength=STREAMLENGTH,
            backend=lic.Backends.RUST_SERIAL,
        )
        self.assertEqual(
            sfield.shape,
            (NUM_CELLS, NUM_CELLS),
        )
        self.assertTrue(numpy.all(numpy.isfinite(sfield)))


class TestComputeLic_Invariances(unittest.TestCase):

    def test_reversed_field_gives_same_lic(
        self,
    ):
        ## reversing the field swaps the forward and backward streamlines, and their sum commutes exactly
        vfield = create_vfield(dtype=numpy.float64)
        sfield_in = create_sfield(dtype=numpy.float64)
        for backend in KERNEL_BACKENDS:
            with self.subTest(backend=backend.value):
                numpy.testing.assert_array_equal(
                    lic.compute_lic(
                        vfield=-vfield,
                        sfield_in=sfield_in,
                        streamlength=STREAMLENGTH,
                        backend=backend,
                    ),
                    lic.compute_lic(
                        vfield=vfield,
                        sfield_in=sfield_in,
                        streamlength=STREAMLENGTH,
                        backend=backend,
                    ),
                )

    def test_weak_field_gives_same_lic(
        self,
    ):
        ## a power of two rescales exactly, and 2^-42 puts every component below the stall threshold before normalising
        vfield = create_vfield(dtype=numpy.float64)
        sfield_in = create_sfield(dtype=numpy.float64)
        weak_vfield = vfield * 2.0**-42
        self.assertLess(
            numpy.max(numpy.abs(weak_vfield)),
            1e-12,
        )
        numpy.testing.assert_array_equal(
            lic.compute_lic(
                vfield=weak_vfield,
                sfield_in=sfield_in,
                streamlength=STREAMLENGTH,
            ),
            lic.compute_lic(
                vfield=vfield,
                sfield_in=sfield_in,
                streamlength=STREAMLENGTH,
            ),
        )

    def test_mirrored_domain_gives_mirrored_lic(
        self,
    ):
        ## flipping the rows and the row component maps every streamline onto its mirror image, pixel for pixel
        vfield = create_vfield(dtype=numpy.float64)
        sfield_in = create_sfield(dtype=numpy.float64)
        mirrored_vfield = numpy.stack([vfield[0, ::-1], -vfield[1, ::-1]])
        for use_periodic_BCs in (True, False):
            with self.subTest(use_periodic_BCs=use_periodic_BCs):
                sfield = lic.compute_lic(
                    vfield=vfield,
                    sfield_in=sfield_in,
                    streamlength=STREAMLENGTH,
                    use_periodic_BCs=use_periodic_BCs,
                )
                mirrored_sfield = lic.compute_lic(
                    vfield=mirrored_vfield,
                    sfield_in=sfield_in[::-1].copy(),
                    streamlength=STREAMLENGTH,
                    use_periodic_BCs=use_periodic_BCs,
                )
                numpy.testing.assert_array_equal(
                    mirrored_sfield[::-1],
                    sfield,
                )

    def test_shifted_periodic_domain_gives_shifted_lic(
        self,
    ):
        ## with periodic boundaries the domain has no edge, so rolling the inputs rolls the LIC, pixel for pixel
        vfield = create_vfield(dtype=numpy.float64)
        sfield_in = create_sfield(dtype=numpy.float64)
        shift = (5, 11)
        sfield = lic.compute_lic(
            vfield=vfield,
            sfield_in=sfield_in,
            streamlength=STREAMLENGTH,
            use_periodic_BCs=True,
        )
        shifted_sfield = lic.compute_lic(
            vfield=numpy.roll(vfield, shift, axis=(1, 2)),
            sfield_in=numpy.roll(sfield_in, shift, axis=(0, 1)),
            streamlength=STREAMLENGTH,
            use_periodic_BCs=True,
        )
        numpy.testing.assert_array_equal(
            shifted_sfield,
            numpy.roll(sfield, shift, axis=(0, 1)),
        )

    def test_zero_field_returns_seed(
        self,
    ):
        ## every streamline stalls in its starting pixel, which still counts itself
        sfield_in = create_sfield(dtype=numpy.float64)
        sfield = lic.compute_lic(
            vfield=numpy.zeros((2, NUM_CELLS, NUM_CELLS)),
            sfield_in=sfield_in,
            streamlength=STREAMLENGTH,
        )
        numpy.testing.assert_array_equal(
            sfield,
            sfield_in.astype(numpy.float32),
        )


class TestComputeLic_DataFormat(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        square_vfield = create_vfield(dtype=numpy.float64)
        square_sfield = create_sfield(dtype=numpy.float64)
        ## fewer rows than columns, so a missed swap changes the shape
        self.vfield_ij: NDArray[Any] = square_vfield[:, :24, :]
        self.sfield_ij: NDArray[Any] = square_sfield[:24, :]
        self.vfield_xy: NDArray[Any] = numpy.swapaxes(self.vfield_ij, 1, 2)

    def test_both_formats_give_the_same_lic(
        self,
    ) -> None:
        for compute_lic_fn in (lic.compute_lic, lic.compute_lic_with_postprocessing):
            for use_own_seed in (True, False):
                with self.subTest(
                        compute_lic_fn=compute_lic_fn.__name__,
                        use_own_seed=use_own_seed,
                ):
                    if use_own_seed:
                        sfield_in_ij = self.sfield_ij
                        sfield_in_xy = self.sfield_ij.T
                    else:
                        sfield_in_ij = None
                        sfield_in_xy = None
                    lic_ij = compute_lic_fn(
                        vfield=self.vfield_ij,
                        sfield_in=sfield_in_ij,
                        streamlength=STREAMLENGTH,
                    )
                    lic_xy = compute_lic_fn(
                        vfield=self.vfield_xy,
                        sfield_in=sfield_in_xy,
                        streamlength=STREAMLENGTH,
                        data_format="xy",
                    )
                    numpy.testing.assert_array_equal(lic_xy, lic_ij.T)

    def test_lines_follow_the_first_component_along_x(
        self,
    ) -> None:
        vfield = numpy.zeros((2, NUM_CELLS, NUM_CELLS))
        vfield[0] = 1.0
        x_axes: dict[lic.DataFormat, int] = {
            "ij": 1,
            "xy": 0,
        }
        for data_format, x_axis in x_axes.items():
            y_axis = 1 - x_axis
            with self.subTest(data_format=data_format):
                sfield = lic.compute_lic(
                    vfield=vfield,
                    streamlength=NUM_CELLS,
                    data_format=data_format,
                )
                differences_along_x = numpy.diff(sfield, axis=x_axis)
                differences_along_y = numpy.diff(sfield, axis=y_axis)
                x_variation = numpy.mean(numpy.abs(differences_along_x))
                y_variation = numpy.mean(numpy.abs(differences_along_y))
                self.assertLess(x_variation, 0.5 * y_variation)

    def test_rejects_unknown_data_format(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "data_format"):
            lic.compute_lic(
                vfield=self.vfield_ij,
                data_format="yx",  # pyright: ignore[reportArgumentType]
            )


class TestComputeLic_InputValidation(unittest.TestCase):

    def test_rejects_2d_vfield(
        self,
    ):
        with self.assertRaises(ValueError):
            lic.compute_lic(vfield=numpy.zeros((NUM_CELLS, NUM_CELLS)))

    def test_rejects_three_components(
        self,
    ):
        with self.assertRaises(ValueError):
            lic.compute_lic(vfield=numpy.zeros((3, NUM_CELLS, NUM_CELLS)))

    def test_rejects_non_finite_vfield(
        self,
    ):
        ## a single inf or NaN would otherwise corrupt the LIC without an error
        for non_finite_value in (numpy.inf, -numpy.inf, numpy.nan):
            with self.subTest(non_finite_value=non_finite_value):
                vfield = create_vfield(dtype=numpy.float64)
                vfield[0, 3, 5] = non_finite_value
                with self.assertRaisesRegex(ValueError, r"index `\(0, 3, 5\)`"):
                    lic.compute_lic(vfield=vfield)

    def test_rejects_mismatched_sfield(
        self,
    ):
        with self.assertRaises(ValueError):
            lic.compute_lic(
                vfield=create_vfield(dtype=numpy.float64),
                sfield_in=numpy.zeros((NUM_CELLS, NUM_CELLS + 1)),
            )

    def test_rejects_non_int_streamlength(
        self,
    ):
        with self.assertRaises(TypeError):
            lic.compute_lic(
                vfield=create_vfield(dtype=numpy.float64),
                streamlength=8.0,  # pyright: ignore[reportArgumentType]
            )

    def test_rejects_unknown_backend(
        self,
    ):
        with self.assertRaises(ValueError):
            lic.compute_lic(
                vfield=create_vfield(dtype=numpy.float64),
                backend="python",
            )

    def test_postprocessing_rejects_short_streamlength(
        self,
    ):
        with self.assertRaises(ValueError):
            lic.compute_lic_with_postprocessing(
                vfield=create_vfield(dtype=numpy.float64),
                streamlength=4,
                verbose=False,
            )


## } U-TEST
