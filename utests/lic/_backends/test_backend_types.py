## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from vegtamr.lic._backends import backend_types

##
## === TEST SUITES
##


class TestResolveBackend(unittest.TestCase):

    def test_accepts_members(
        self,
    ):
        for backend in backend_types.Backends:
            self.assertIs(
                backend_types.resolve_backend(backend),
                backend,
            )

    def test_accepts_values(
        self,
    ):
        for backend in backend_types.Backends:
            self.assertIs(
                backend_types.resolve_backend(backend.value),
                backend,
            )

    def test_rejects_unknown_values(
        self,
    ):
        for unknown_value in ("python", "rust", "numba", ""):
            with self.assertRaises(ValueError):
                backend_types.resolve_backend(unknown_value)


## } U-TEST
