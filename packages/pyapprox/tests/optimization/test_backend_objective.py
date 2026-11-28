"""Points of a backend objective: values, gradients and Hessian products
equal the objective's bundle, are checked by finite differences, keep the
autodiff graph, and refuse what was not declared."""

from typing import Callable, Generic, Union

import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.derivatives import Derivatives
from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.point_function import PointObjectiveFunction
from pyapprox.optimization.points import (
    PointCapabilities,
    PointObjectiveProtocol,
    PointProtocol,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

VALUE = Needs()
VALUE_GRAD = Needs(gradient=True)
ALL = Needs(gradient=True, hvp=True)


class Quadratic(Generic[Array]):
    """f(x) = x^T Q x / 2 + b^T x with Q symmetric positive definite."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._Q = bkd.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
        self._b = bkd.asarray([[1.0], [-2.0], [0.5]])

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 3

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        Qx = self._bkd.dot(self._Q, samples)
        return self._bkd.sum(samples * (0.5 * Qx + self._b), axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        return (self._bkd.dot(self._Q, sample) + self._b).T

    def hvp(self, sample: Array, vec: Array) -> Array:
        return self._bkd.dot(self._Q, vec)

    def derivatives(self) -> Derivatives[Array]:
        return Derivatives.second_order(self.jacobian, self.hvp)


class Rosenbrock(Generic[Array]):
    """The 3-variable Rosenbrock function with an analytic jacobian and
    hvp, and a value written with backend operations only."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 3

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        lo, hi = samples[:-1], samples[1:]
        terms = 100.0 * (hi - lo**2) ** 2 + (1.0 - lo) ** 2
        return self._bkd.sum(terms, axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        x = sample[:, 0]
        bkd = self._bkd
        lo, hi = x[:-1], x[1:]
        first = -400.0 * lo * (hi - lo**2) - 2.0 * (1.0 - lo)
        second = 200.0 * (hi - lo**2)
        grad = bkd.concatenate([first, bkd.zeros((1,))]) + bkd.concatenate(
            [bkd.zeros((1,)), second]
        )
        return grad[None, :]

    def hvp(self, sample: Array, vec: Array) -> Array:
        x, v = sample[:, 0], vec[:, 0]
        bkd = self._bkd
        lo, hi = x[:-1], x[1:]
        vlo, vhi = v[:-1], v[1:]
        diag = 1200.0 * lo**2 - 400.0 * hi + 2.0
        off = -400.0 * lo
        hv = bkd.concatenate([diag * vlo + off * vhi, bkd.zeros((1,))])
        hv = hv + bkd.concatenate([bkd.zeros((1,)), off * vlo + 200.0 * vhi])
        return hv[:, None]

    def derivatives(self) -> Derivatives[Array]:
        return Derivatives.second_order(self.jacobian, self.hvp)


TestFunction = Callable[[Backend[Array]], Union[Quadratic[Array], Rosenbrock[Array]]]


def _sample(bkd: Backend[Array]) -> Array:
    return bkd.asarray([[0.3], [-0.7], [1.2]])


@pytest.mark.parametrize("cls", [Quadratic, Rosenbrock])
class TestBackendPoint:
    def test_matches_bundle(
        self, bkd: Backend[Array], cls: TestFunction[Array]
    ) -> None:
        function = cls(bkd)
        objective = BackendObjective(function)
        x = _sample(bkd)
        point = objective.at(x, ALL)
        bkd.assert_allclose(point.value(), function(x), rtol=1e-12)
        bkd.assert_allclose(point.gradient(), function.jacobian(x).T, rtol=1e-12)
        vecs = bkd.asarray([[1.0, 0.0], [0.5, 2.0], [-1.0, 1.0]])
        expected = bkd.hstack(
            [function.hvp(x, vecs[:, 0:1]), function.hvp(x, vecs[:, 1:2])]
        )
        bkd.assert_allclose(point.hvp(vecs), expected, rtol=1e-12)

    def test_graph_survives(
        self, autodiff_bkd: AutodiffBackend[Array], cls: TestFunction[Array]
    ) -> None:
        bkd = autodiff_bkd
        objective = BackendObjective(cls(bkd))
        x = _sample(bkd)

        def value(params: Array) -> Array:
            return objective.at(params[:, None], VALUE).value()[0]

        bkd.assert_allclose(
            bkd.jacobian(value, x[:, 0]),
            objective.at(x, VALUE_GRAD).gradient().T,
            rtol=1e-10,
        )


def test_derivative_checker(bkd: Backend[Array]) -> None:
    """On Rosenbrock: a quadratic's Hessian is constant, so its finite
    differences sit at rounding error and the ratio says nothing."""
    checker = DerivativeChecker(
        PointObjectiveFunction(BackendObjective(Rosenbrock(bkd)), bkd)
    )
    errors = checker.check_derivatives(_sample(bkd))
    assert bkd.to_float(checker.error_ratio(errors[0])) <= 1e-6
    assert bkd.to_float(checker.error_ratio(errors[1])) <= 1e-6


class TestBackendObjective:
    def test_satisfies_protocols(self, numpy_bkd: Backend[Array]) -> None:
        objective = BackendObjective(Quadratic(numpy_bkd))
        assert isinstance(objective, PointObjectiveProtocol)
        assert isinstance(objective.at(_sample(numpy_bkd), VALUE), PointProtocol)
        assert objective.at(_sample(numpy_bkd), VALUE).is_current()

    def test_capabilities_follow_bundle(self, numpy_bkd: Backend[Array]) -> None:
        assert BackendObjective(Quadratic(numpy_bkd)).capabilities() == (
            PointCapabilities(gradient=True, hvp=True)
        )

    def test_copies_x(self, bkd: Backend[Array]) -> None:
        function = Quadratic(bkd)
        x = _sample(bkd)
        point = BackendObjective(function).at(x, VALUE)
        x = bkd.asarray([[9.0], [9.0], [9.0]])
        bkd.assert_allclose(point.x(), _sample(bkd))
        bkd.assert_allclose(point.value(), function(_sample(bkd)), rtol=1e-12)

    def test_undeclared_requests_raise(self, numpy_bkd: Backend[Array]) -> None:
        point = BackendObjective(Quadratic(numpy_bkd)).at(_sample(numpy_bkd), VALUE)
        with pytest.raises(ValueError, match="gradient was not declared"):
            point.gradient()
        with pytest.raises(ValueError, match="Hessian-vector product"):
            point.hvp(numpy_bkd.ones((3, 1)))
        no_value = BackendObjective(Quadratic(numpy_bkd)).at(
            _sample(numpy_bkd), Needs(value=False, gradient=True)
        )
        with pytest.raises(ValueError, match="value was not declared"):
            no_value.value()

    def test_needs_beyond_capabilities_raise(self, numpy_bkd: Backend[Array]) -> None:
        objective = BackendObjective(Quadratic(numpy_bkd))
        with pytest.raises(ValueError, match="exceed"):
            objective.at(_sample(numpy_bkd), Needs(tangent=True))

    def test_wrong_shape_raises(self, numpy_bkd: Backend[Array]) -> None:
        objective = BackendObjective(Quadratic(numpy_bkd))
        with pytest.raises(ValueError):
            objective.at(numpy_bkd.ones((3,)), VALUE)
        point = objective.at(_sample(numpy_bkd), ALL)
        with pytest.raises(ValueError):
            point.hvp(numpy_bkd.ones((2, 1)))

    def test_refuses_vector_valued(self, numpy_bkd: Backend[Array]) -> None:
        class TwoOutputs(Quadratic[Array]):
            def nqoi(self) -> int:
                return 2

        with pytest.raises(ValueError, match="nqoi 1"):
            BackendObjective(TwoOutputs(numpy_bkd))

    def test_refuses_non_objective(self) -> None:
        with pytest.raises(TypeError, match="ObjectiveProtocol"):
            BackendObjective(object())  # type: ignore[arg-type]
