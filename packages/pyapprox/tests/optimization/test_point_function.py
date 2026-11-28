"""A point objective read as a function: values per column, a bundle that
follows the points' capabilities, and a fresh point per evaluation."""

from typing import Generic, List

import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.derivatives import Derivatives
from pyapprox.functions.needs import Needs
from pyapprox.linalg.backend_dense import BackendVectorSpace
from pyapprox.optimization.backend_objective import BackendObjective, BackendPoint
from pyapprox.optimization.point_function import PointObjectiveFunction
from pyapprox.optimization.points import PointCapabilities
from pyapprox.util.backends.protocols import Array, Backend


class Cubic(Generic[Array]):
    """f(x) = sum_i x_i^3 over two variables; bundle chosen by the test."""

    def __init__(self, bkd: Backend[Array], second_order: bool) -> None:
        self._bkd = bkd
        self._derivatives = (
            Derivatives.second_order(self.jacobian, self.hvp)
            if second_order
            else Derivatives.first_order(self.jacobian)
        )

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return self._bkd.sum(samples**3, axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        return 3.0 * (sample**2).T

    def hvp(self, sample: Array, vec: Array) -> Array:
        return 6.0 * sample * vec

    def derivatives(self) -> Derivatives[Array]:
        return self._derivatives


class CountingObjective(Generic[Array]):
    """Wraps a backend objective and records every point it opens."""

    def __init__(self, inner: BackendObjective[Array]) -> None:
        self._inner = inner
        self.opened: List[Needs] = []

    def space(self) -> BackendVectorSpace[Array]:
        return self._inner.space()

    def capabilities(self) -> PointCapabilities:
        return self._inner.capabilities()

    def at(self, x: Array, needs: Needs) -> BackendPoint[Array]:
        self.opened.append(needs)
        return self._inner.at(x, needs)


class TestPointObjectiveFunction:
    def test_values_per_column(self, bkd: Backend[Array]) -> None:
        cubic = Cubic(bkd, second_order=True)
        function = PointObjectiveFunction(BackendObjective(cubic), bkd)
        samples = bkd.asarray([[1.0, -2.0, 0.5], [0.0, 3.0, 1.5]])
        bkd.assert_allclose(function(samples), cubic(samples), rtol=1e-12)
        assert function.nvars() == 2 and function.nqoi() == 1

    def test_derivatives_pass_checker(self, bkd: Backend[Array]) -> None:
        function = PointObjectiveFunction(
            BackendObjective(Cubic(bkd, second_order=True)), bkd
        )
        checker = DerivativeChecker(function)
        errors = checker.check_derivatives(bkd.asarray([[0.4], [-1.1]]))
        assert bkd.to_float(checker.error_ratio(errors[0])) <= 1e-6
        assert bkd.to_float(checker.error_ratio(errors[1])) <= 1e-6

    def test_bundle_follows_capabilities(self, numpy_bkd: Backend[Array]) -> None:
        first = PointObjectiveFunction(
            BackendObjective(Cubic(numpy_bkd, second_order=False)), numpy_bkd
        )
        assert first.derivatives().jacobian is not None
        assert first.derivatives().hvp is None

    def test_fresh_point_per_call(self, numpy_bkd: Backend[Array]) -> None:
        counting = CountingObjective(
            BackendObjective(Cubic(numpy_bkd, second_order=True))
        )
        function = PointObjectiveFunction(counting, numpy_bkd)
        sample = numpy_bkd.asarray([[0.4], [-1.1]])
        jacobian = function.derivatives().jacobian
        hvp = function.derivatives().hvp
        assert jacobian is not None and hvp is not None
        function(numpy_bkd.hstack([sample, sample]))
        jacobian(sample)
        hvp(sample, numpy_bkd.ones((2, 1)))
        assert counting.opened == [
            Needs(),
            Needs(),
            Needs(value=False, gradient=True),
            Needs(value=False, hvp=True),
        ]

    def test_refuses_non_point_objective(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="PointObjectiveProtocol"):
            PointObjectiveFunction(
                Cubic(numpy_bkd, second_order=True),  # type: ignore[arg-type]
                numpy_bkd,
            )

    def test_refuses_bad_shapes(self, numpy_bkd: Backend[Array]) -> None:
        function = PointObjectiveFunction(
            BackendObjective(Cubic(numpy_bkd, second_order=True)), numpy_bkd
        )
        with pytest.raises(ValueError):
            function(numpy_bkd.ones((3, 1)))
