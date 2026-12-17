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
from vegtamr.lic import _advect_streamlines

##
## === HELPER FUNCTIONS
##


def compute_expected_uniform_lic(
    *,
    sfield_in: NDArray[Any],
    streamlength: int,
) -> NDArray[Any]:
    """
    Return the LIC of `sfield_in` under a uniform field along the columns with periodic BCs: each row convolved with the
    taper weights, which a streamline steps through one cell at a time in both directions.
    """
    taper_weights = numpy.array(
        [
            _advect_streamlines.taper_pixel_contribution(
                streamlength=streamlength,
                step_index=step_index,
            ) for step_index in range(streamlength)
        ],
    )
    weighted_sum = numpy.zeros_like(sfield_in)
    for step_index in range(streamlength):
        forward_sfield = numpy.roll(sfield_in, -step_index, axis=1)
        backward_sfield = numpy.roll(sfield_in, step_index, axis=1)
        weighted_sum += taper_weights[step_index] * (forward_sfield + backward_sfield)
    return weighted_sum / (2 * numpy.sum(taper_weights))


def compute_kernel_lic(
    *,
    vfield: NDArray[Any],
    sfield_in: NDArray[Any],
    streamlength: int,
) -> NDArray[Any]:
    _, num_rows, num_cols = vfield.shape
    sfield_out = numpy.zeros((num_rows, num_cols))
    for row_index in range(num_rows):
        for col_index in range(num_cols):
            sfield_out[row_index, col_index] = _advect_streamlines.compute_pixel_intensity(
                vfield=vfield,
                sfield_in=sfield_in,
                row_index=row_index,
                col_index=col_index,
                streamlength=streamlength,
                use_periodic_BCs=True,
            )
    return sfield_out


##
## === TEST SUITES
##


class TestComputePixelIntensity_UniformField(unittest.TestCase):

    def setUp(
        self,
    ):
        self.num_cells: int = 16
        self.streamlength: int = 5
        self.sfield_in: NDArray[Any] = numpy.random.default_rng(0).random((self.num_cells, self.num_cells))

    def test_field_along_cols_convolves_rows(
        self,
    ):
        vfield = numpy.zeros((2, self.num_cells, self.num_cells))
        vfield[0] = 1.0
        numpy.testing.assert_allclose(
            compute_kernel_lic(
                vfield=vfield,
                sfield_in=self.sfield_in,
                streamlength=self.streamlength,
            ),
            compute_expected_uniform_lic(
                sfield_in=self.sfield_in,
                streamlength=self.streamlength,
            ),
            rtol=1e-12,
        )

    def test_field_along_rows_convolves_cols(
        self,
    ):
        vfield = numpy.zeros((2, self.num_cells, self.num_cells))
        vfield[1] = 1.0
        numpy.testing.assert_allclose(
            compute_kernel_lic(
                vfield=vfield,
                sfield_in=self.sfield_in,
                streamlength=self.streamlength,
            ),
            compute_expected_uniform_lic(
                sfield_in=self.sfield_in.T,
                streamlength=self.streamlength,
            ).T,
            rtol=1e-12,
        )


## } U-TEST
