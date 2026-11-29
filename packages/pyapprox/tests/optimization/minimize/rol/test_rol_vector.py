"""RolVectors: backend columns into and out of ROL's C++ vectors, in the
backend's configured dtype, as copies, and its refusals."""

import pytest

pytest.importorskip("pyrol")

import numpy as np  # noqa: E402
import pyrol  # noqa: E402

from pyapprox.optimization.minimize.rol.rol_vector import (  # noqa: E402
    RolStdVector,
    RolVectors,
)
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402

ENTRIES = [-3.0, -0.5, 0.0, 0.25, 2.0]


def _column(bkd: Backend[Array], entries: list[float]) -> Array:
    return bkd.asarray([[e] for e in entries])


class TestRolVectors:
    def test_round_trip_in_the_configured_dtype(
        self, config_bkd: Backend[Array]
    ) -> None:
        """ROL holds doubles; columns come back in the backend's dtype on
        its device (the entries are exact in single precision)."""
        bkd = config_bkd
        vectors = RolVectors(bkd)
        vector = vectors.vector(_column(bkd, ENTRIES))
        assert isinstance(vector, RolStdVector)
        assert vector.dimension() == len(ENTRIES)
        column = vectors.column(vector)
        assert column.dtype == bkd.real_dtype()
        bkd.assert_allclose(column, _column(bkd, ENTRIES), rtol=0.0)

    def test_write_fills_rols_vector(self, config_bkd: Backend[Array]) -> None:
        bkd = config_bkd
        vectors = RolVectors(bkd)
        vector = vectors.vector(bkd.zeros((len(ENTRIES), 1)))
        vectors.write(vector, _column(bkd, ENTRIES))
        bkd.assert_allclose(vectors.column(vector), _column(bkd, ENTRIES), rtol=0.0)

    def test_columns_are_copies(self, bkd: Backend[Array]) -> None:
        """A column read out never changes when ROL's vector does, and a
        vector made from a column never changes when the column's source
        is overwritten."""
        vectors = RolVectors(bkd)
        vector = vectors.vector(_column(bkd, ENTRIES))
        held = vectors.column(vector)
        vectors.write(vector, bkd.zeros((len(ENTRIES), 1)))
        bkd.assert_allclose(held, _column(bkd, ENTRIES), rtol=0.0)
        source = np.array([[1.0], [2.0]])
        made = RolVectors(bkd).vector(bkd.asarray(source))
        source[:] = 0.0
        bkd.assert_allclose(
            RolVectors(bkd).column(made), bkd.asarray([[1.0], [2.0]]), rtol=0.0
        )

    def test_reads_vectors_rol_builds(self, bkd: Backend[Array]) -> None:
        """Clones and duals are built in C++, as instances of pyrol's bound
        class only, not of the class pyrol exposes."""
        vectors = RolVectors(bkd)
        vector = vectors.vector(_column(bkd, ENTRIES))
        bkd.assert_allclose(
            vectors.column(vector.clone()), bkd.zeros((len(ENTRIES), 1))
        )
        vectors.write(vector.dual(), _column(bkd, ENTRIES))

    def test_rols_bounds_project_in_cpp(self, bkd: Backend[Array]) -> None:
        vectors = RolVectors(bkd)
        bounds = pyrol.Bounds(
            vectors.vector(_column(bkd, [-1.0, 0.0])),
            vectors.vector(_column(bkd, [1.0, 2.0])),
        )
        x = vectors.vector(_column(bkd, [3.0, -4.0]))
        bounds.project(x)
        bkd.assert_allclose(vectors.column(x), _column(bkd, [1.0, 0.0]))

    def test_refuses_a_non_column(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        vectors = RolVectors(bkd)
        with pytest.raises(ValueError, match="shape"):
            vectors.vector(bkd.zeros((2,)))
        vector = vectors.vector(bkd.zeros((2, 1)))
        with pytest.raises(ValueError, match="shape"):
            vectors.write(vector, bkd.zeros((3, 1)))
        with pytest.raises(ValueError, match="shape"):
            vectors.write(vector, bkd.zeros((2,)))

    def test_refuses_a_foreign_vector(self, numpy_bkd: Backend[Array]) -> None:
        from pyrol.vectors import NumPyVector

        vectors = RolVectors(numpy_bkd)
        with pytest.raises(TypeError, match="StdVector"):
            vectors.column(NumPyVector(np.zeros(2)))
        with pytest.raises(TypeError, match="StdVector"):
            vectors.write(object(), numpy_bkd.zeros((2, 1)))  # type: ignore[arg-type]
