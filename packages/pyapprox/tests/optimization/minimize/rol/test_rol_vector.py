"""BackendRolVector: ROL's vector operations on backend columns, without
writing into a column handed out, and its refusals."""

import pytest

pytest.importorskip("pyrol")

import pyrol  # noqa: E402

from pyapprox.optimization.minimize.rol.rol_vector import (  # noqa: E402
    BackendRolVector,
)
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402


def _vector(bkd: Backend[Array], entries: list[float]) -> BackendRolVector[Array]:
    return BackendRolVector(bkd.asarray([[e] for e in entries]), bkd)


class TestBackendRolVector:
    def test_linear_algebra(self, bkd: Backend[Array]) -> None:
        a = _vector(bkd, [1.0, -2.0, 3.0])
        b = _vector(bkd, [0.5, 4.0, -1.0])
        bkd.assert_allclose(bkd.asarray([a.dot(b)]), bkd.asarray([-10.5]))
        bkd.assert_allclose(bkd.asarray([a.norm()]), bkd.asarray([14.0**0.5]))
        a.axpy(2.0, b)
        bkd.assert_allclose(a.column(), bkd.asarray([[2.0], [6.0], [1.0]]))
        a.plus(b)
        a.scale(-1.0)
        bkd.assert_allclose(a.column(), bkd.asarray([[-2.5], [-10.0], [0.0]]))
        assert a.dimension() == 3

    def test_fills_clone_and_basis(self, bkd: Backend[Array]) -> None:
        a = _vector(bkd, [1.0, 2.0])
        clone = a.clone()
        assert isinstance(clone, BackendRolVector)
        bkd.assert_allclose(clone.column(), bkd.zeros((2, 1)))
        bkd.assert_allclose(a.basis(1).column(), bkd.asarray([[0.0], [1.0]]))
        a.setScalar(7.0)
        bkd.assert_allclose(a.column(), bkd.full((2, 1), 7.0))
        a.zero()
        bkd.assert_allclose(a.column(), bkd.zeros((2, 1)))

    def test_never_writes_into_a_column_handed_out(self, bkd: Backend[Array]) -> None:
        a = _vector(bkd, [1.0, 2.0])
        held = a.column()
        a.scale(3.0)
        a.plus(_vector(bkd, [1.0, 1.0]))
        a.setScalar(0.0)
        bkd.assert_allclose(held, bkd.asarray([[1.0], [2.0]]))

    def test_keeps_the_column_dtype(self, bkd: Backend[Array]) -> None:
        a = _vector(bkd, [1.0, 2.0])
        a.scale(2.0)
        a.setScalar(1.0)
        assert a.column().dtype == bkd.real_dtype()

    def test_bounds_project_through_elementwise_operations(
        self, bkd: Backend[Array]
    ) -> None:
        """ROL's bounds clip through applyBinary with its own functions."""
        bounds = pyrol.Bounds(_vector(bkd, [-1.0, 0.0]), _vector(bkd, [1.0, 2.0]))
        x = _vector(bkd, [3.0, -4.0])
        bounds.project(x)
        bkd.assert_allclose(x.column(), bkd.asarray([[1.0], [0.0]]))

    def test_refuses_a_non_column(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="shape"):
            BackendRolVector(bkd.zeros((2,)), bkd)
        with pytest.raises(ValueError, match="shape"):
            _vector(bkd, [1.0, 2.0]).set_column(bkd.zeros((3, 1)))

    def test_refuses_a_foreign_vector(self, numpy_bkd: Backend[Array]) -> None:
        import numpy as np
        from pyrol.vectors import NumPyVector

        with pytest.raises(TypeError, match="BackendRolVector"):
            _vector(numpy_bkd, [1.0, 2.0]).plus(NumPyVector(np.zeros(2)))
