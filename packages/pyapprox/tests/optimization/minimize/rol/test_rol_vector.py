"""BackendRolVector: ROL's vector operations on backend columns, without
writing into a column handed out, and its refusals."""

import functools
import operator
from typing import Callable, Generic

import pytest

pytest.importorskip("pyrol")

import pyrol  # noqa: E402
from pyrol.pyrol import ROL  # noqa: E402

from pyapprox.optimization.backend_objective import BackendObjective  # noqa: E402
from pyapprox.optimization.formulation import Formulation  # noqa: E402
from pyapprox.optimization.iterate import Iterate  # noqa: E402
from pyapprox.optimization.minimize.rol.rol_solver import (  # noqa: E402
    BackendRolSolver,
)
from pyapprox.optimization.minimize.rol.rol_vector import (  # noqa: E402
    BackendRolVector,
)
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402
from tests._helpers.optimizer_fixtures import Rosenbrock  # noqa: E402

E = ROL.Elementwise
ENTRIES = [-3.0, -0.5, 0.0, 0.25, 2.0]
OTHERS = [1.0, -1.5, 0.0, 0.75, -2.0]


def _vector(bkd: Backend[Array], entries: list[float]) -> BackendRolVector[Array]:
    return BackendRolVector(bkd.asarray([[e] for e in entries]), bkd)


def _column(bkd: Backend[Array], entries: list[float]) -> Array:
    return bkd.asarray([[e] for e in entries])


class _PerEntryOps(Generic[Array]):
    """The vector's elementwise operations as one Python call per entry,
    the reference the C++ round trip must reproduce."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def _entries(self, vector: BackendRolVector[Array]) -> list[float]:
        column = vector.column()
        return [self._bkd.to_float(column[i, 0]) for i in range(column.shape[0])]

    def apply_unary(
        self, vector: BackendRolVector[Array], op: E.UnaryFunction_double_t
    ) -> None:
        vector.set_column(
            _column(self._bkd, [op.apply(e) for e in self._entries(vector)])
        )

    def apply_binary(
        self,
        vector: BackendRolVector[Array],
        op: E.BinaryFunction_double_t,
        other: BackendRolVector[Array],
    ) -> None:
        pairs = zip(self._entries(vector), self._entries(other))
        vector.set_column(_column(self._bkd, [op.apply(a, b) for a, b in pairs]))

    def reduce(
        self, vector: BackendRolVector[Array], op: E.ReductionOp_double_t
    ) -> float:
        bkd, column = self._bkd, vector.column()
        kind = op.reductionType()
        if kind == E.REDUCE_MIN:
            return bkd.to_float(bkd.min(column))
        if kind == E.REDUCE_MAX:
            return bkd.to_float(bkd.max(column))
        if kind == E.REDUCE_SUM:
            return bkd.to_float(bkd.sum(column))
        entries = self._entries(vector)
        if kind == E.REDUCE_AND:
            return 1.0 if all(e != 0.0 for e in entries) else 0.0
        if kind == E.REDUCE_BOR:
            return float(functools.reduce(operator.or_, map(int, entries), 0))
        raise NotImplementedError(f"unknown ROL reduction {kind}")


class TestBackendRolVectorElementwise:
    """applyUnary, applyBinary and reduce run ROL's C++ function on a host
    copy of the column."""

    @pytest.mark.parametrize(
        "make_op", [E.AbsoluteValue_double_t, E.Sign_double_t], ids=["abs", "sign"]
    )
    def test_apply_unary_matches_per_entry(
        self,
        bkd: Backend[Array],
        make_op: Callable[[], E.UnaryFunction_double_t],
    ) -> None:
        op = make_op()
        vector = _vector(bkd, ENTRIES)
        expected = _vector(bkd, ENTRIES)
        _PerEntryOps(bkd).apply_unary(expected, op)
        vector.applyUnary(op)
        bkd.assert_allclose(vector.column(), expected.column(), rtol=0.0)
        assert vector.column().dtype == bkd.real_dtype()

    @pytest.mark.parametrize(
        "make_op",
        [E.Max_double_t, E.Min_double_t, E.Multiply_double_t],
        ids=["max", "min", "multiply"],
    )
    def test_apply_binary_matches_per_entry(
        self,
        bkd: Backend[Array],
        make_op: Callable[[], E.BinaryFunction_double_t],
    ) -> None:
        op = make_op()
        other = _vector(bkd, OTHERS)
        vector = _vector(bkd, ENTRIES)
        expected = _vector(bkd, ENTRIES)
        _PerEntryOps(bkd).apply_binary(expected, op, other)
        vector.applyBinary(op, other)
        bkd.assert_allclose(vector.column(), expected.column(), rtol=0.0)
        bkd.assert_allclose(other.column(), _column(bkd, OTHERS), rtol=0.0)
        assert vector.column().dtype == bkd.real_dtype()

    def test_ops_keep_the_configured_dtype_and_device(
        self, config_bkd: Backend[Array]
    ) -> None:
        """The C++ round trip works in doubles, but its results return in
        the column's dtype on its device, so a single-precision or MPS
        backend keeps working (the entries are exact in single precision)."""
        bkd = config_bkd
        vector = _vector(bkd, ENTRIES)
        vector.applyBinary(E.Max_double_t(), _vector(bkd, OTHERS))
        vector.applyUnary(E.AbsoluteValue_double_t())
        assert vector.column().dtype == bkd.real_dtype()
        expected = [abs(max(a, b)) for a, b in zip(ENTRIES, OTHERS)]
        bkd.assert_allclose(vector.column(), _column(bkd, expected), rtol=0.0)

    @pytest.mark.parametrize(
        "make_op",
        [E.ReductionMin_double_t, E.ReductionMax_double_t, E.ReductionSum_double_t],
        ids=["min", "max", "sum"],
    )
    def test_reduce_matches_per_entry(
        self,
        bkd: Backend[Array],
        make_op: Callable[[], E.ReductionOp_double_t],
    ) -> None:
        op = make_op()
        vector = _vector(bkd, ENTRIES)
        expected = _PerEntryOps(bkd).reduce(vector, op)
        bkd.assert_allclose(
            bkd.asarray([vector.reduce(op)]), bkd.asarray([expected]), rtol=0.0
        )

    def test_reduce_max_has_rols_cpp_start(self, bkd: Backend[Array]) -> None:
        """ROL's maximum starts from the smallest positive double, so over
        negative entries it returns that, not the largest entry."""
        vector = _vector(bkd, [-3.0, -1.0])
        bkd.assert_allclose(
            bkd.asarray([vector.reduce(E.ReductionMax_double_t())]),
            bkd.asarray([2.2250738585072014e-308]),
            rtol=0.0,
        )

    def test_never_writes_into_the_column(self, bkd: Backend[Array]) -> None:
        vector = _vector(bkd, ENTRIES)
        held = vector.column()
        vector.applyUnary(E.AbsoluteValue_double_t())
        assert vector.column() is not held
        held = vector.column()
        vector.applyBinary(E.Multiply_double_t(), _vector(bkd, OTHERS))
        assert vector.column() is not held
        bkd.assert_allclose(held, _column(bkd, [abs(e) for e in ENTRIES]), rtol=0.0)

    def test_apply_binary_refuses_a_shape_mismatch(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="differ in shape"):
            _vector(bkd, [1.0, 2.0]).applyBinary(
                E.Max_double_t(), _vector(bkd, [1.0, 2.0, 3.0])
            )

    def test_bounded_run_matches_the_per_entry_ops(
        self, bkd: Backend[Array], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bounded Rosenbrock, n = 10 in [-2, 2]^n, ROL's default Lin-More
        trust region: the C++ round trip reaches the per-entry run's
        iterate in as many iterations (31, at the local minimum near
        x_1 = -1). Timing, not asserted: at n = 1000, 100 iterations took
        8.7 s with the per-entry ops and 0.4 s with the round trip."""
        nvars = 10
        x0 = _column(bkd, [-1.2 if i % 2 == 0 else 1.0 for i in range(nvars)])
        bounds = bkd.asarray([[-2.0, 2.0]] * nvars)

        def run() -> tuple[Array, int]:
            result = BackendRolSolver(bkd).minimize(
                Formulation(BackendObjective(Rosenbrock(bkd, nvars)), bounds),
                Iterate(bkd.copy(x0)),
            )
            assert result.success()
            return result.optima(), result.nit()

        x_new, nit_new = run()
        per_entry = _PerEntryOps(bkd)
        with monkeypatch.context() as patch:
            # Plain functions, so each binds the vector it is called on.
            patch.setattr(
                BackendRolVector,
                "applyUnary",
                lambda vector, op: per_entry.apply_unary(vector, op),
            )
            patch.setattr(
                BackendRolVector,
                "applyBinary",
                lambda vector, op, other: per_entry.apply_binary(vector, op, other),
            )
            patch.setattr(
                BackendRolVector,
                "reduce",
                lambda vector, op: per_entry.reduce(vector, op),
            )
            x_old, nit_old = run()
        assert nit_new == nit_old == 31
        bkd.assert_allclose(x_new, x_old, rtol=1e-12)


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
