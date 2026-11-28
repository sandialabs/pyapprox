"""A formulation's validation of its objective, bounds and constraints."""

from typing import Generic

import pytest

from pyapprox.functions.derivatives import Derivatives
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.util.backends.protocols import Array, Backend


class SumOfSquares(Generic[Array]):
    """f(x) = sum_i x_i^2 over two variables."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return self._bkd.sum(samples * samples, axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        return 2.0 * sample.T

    def derivatives(self) -> Derivatives[Array]:
        return Derivatives.first_order(self.jacobian)


class TestFormulation:
    def test_defaults(self, bkd: Backend[Array]) -> None:
        formulation: Formulation[Array, Array, object] = Formulation(
            BackendObjective(SumOfSquares(bkd))
        )
        assert formulation.bounds is None
        assert formulation.constraints == ()

    def test_bounds_block(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray([[-1.0, 1.0], [-float("inf"), 2.0]])
        formulation: Formulation[Array, Array, object] = Formulation(
            BackendObjective(SumOfSquares(bkd)), bounds
        )
        assert formulation.bounds is bounds

    def test_bounds_need_two_columns(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="two columns"):
            Formulation(
                BackendObjective(SumOfSquares(numpy_bkd)), numpy_bkd.ones((2, 3))
            )

    def test_bounds_need_design_rows(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="shape"):
            Formulation(
                BackendObjective(SumOfSquares(numpy_bkd)), numpy_bkd.ones((3, 2))
            )

    def test_constraints_must_be_tuple(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="tuple"):
            Formulation(
                BackendObjective(SumOfSquares(numpy_bkd)),
                constraints=[object()],  # type: ignore[arg-type]
            )

    def test_refuses_non_objective(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="PointObjectiveProtocol"):
            Formulation(SumOfSquares(numpy_bkd))  # type: ignore[arg-type]

    def test_frozen(self, numpy_bkd: Backend[Array]) -> None:
        formulation: Formulation[Array, Array, object] = Formulation(
            BackendObjective(SumOfSquares(numpy_bkd))
        )
        with pytest.raises(AttributeError):
            formulation.bounds = numpy_bkd.ones((2, 2))  # type: ignore[misc]
