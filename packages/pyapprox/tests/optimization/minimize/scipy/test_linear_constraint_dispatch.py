"""The SciPy optimizers treat any LinearConstraintProtocol as linear, not
only PyApproxLinearConstraint, and convert constraints in the order given."""

from typing import Generic, List

from scipy.optimize import LinearConstraint, NonlinearConstraint

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.run_protocols import ScipyConstraint
from pyapprox.optimization.minimize.scipy.scipy_constraint_factory import (
    convert_constraints,
)
from pyapprox.optimization.minimize.scipy.scipy_differential_evolution import (
    ScipyDifferentialEvolution,
)
from pyapprox.optimization.minimize.scipy.scipy_slsqp import ScipySLSQP
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ScipyTrustConstr,
)
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    QuadraticWithJacobianAndHVP,
    SumConstraintWithJacobian,
)

BOX = [[-2.0, 2.0], [-2.0, 2.0]]
INF = float("inf")


class _UserLinearConstraint(Generic[Array]):
    """``lb <= A x <= ub``, written by a user: satisfies
    LinearConstraintProtocol without being a PyApproxLinearConstraint."""

    def __init__(self, bkd: Backend[Array], A: Array, lb: Array, ub: Array) -> None:
        self._bkd = bkd
        self._A = A
        self._lb = lb
        self._ub = ub

    def A(self) -> Array:
        return self._A

    def lb(self) -> Array:
        return self._lb

    def ub(self) -> Array:
        return self._ub

    def bkd(self) -> Backend[Array]:
        return self._bkd


def _sum_at_least_one(bkd: Backend[Array]) -> _UserLinearConstraint[Array]:
    """x0 + x1 >= 1."""
    return _UserLinearConstraint(
        bkd, bkd.asarray([[1.0, 1.0]]), bkd.asarray([1.0]), bkd.asarray([INF])
    )


class TestUserLinearConstraint:
    def test_slsqp(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. x0 + x1 >= 1: optimum (0.5, 0.5).
        result = ScipySLSQP(BackendCoordinates(bkd), ftol=1e-12).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                bkd.asarray(BOX),
                (_sum_at_least_one(bkd),),
            ),
            Iterate(bkd.asarray([[1.5], [1.5]])),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-6)

    def test_trust_constr(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. 1 <= x0 + x1 <= 10: optimum (0.5, 0.5). The finite
        # upper bound matters: with an infinite one trust-constr reports
        # gtol success about 8e-5 from the optimum.
        constraint = _UserLinearConstraint(
            bkd, bkd.asarray([[1.0, 1.0]]), bkd.asarray([1.0]), bkd.asarray([10.0])
        )
        result = ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobianAndHVP(bkd, [0.0, 0.0])),
                bkd.asarray(BOX),
                (constraint,),
            ),
            Iterate(bkd.asarray([[1.5], [1.5]])),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-5)

    def test_differential_evolution(self, bkd: Backend[Array]) -> None:
        # min |x - (1, 1)|^2 s.t. x0 + x1 <= 1: optimum (0.5, 0.5).
        constraint = _UserLinearConstraint(
            bkd, bkd.asarray([[1.0, 1.0]]), bkd.asarray([-INF]), bkd.asarray([1.0])
        )
        result = ScipyDifferentialEvolution(
            BackendCoordinates(bkd), maxiter=200, seed=3, polish=True
        ).minimize(
            Formulation(
                BackendObjective(QuadraticNoDerivatives(bkd, [1.0, 1.0])),
                bkd.asarray(BOX),
                (constraint,),
            ),
            Iterate(bkd.zeros((2, 1))),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-4)


class TestConvertConstraints:
    def test_keeps_the_order_given(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        constraints: List[ScipyConstraint[Array]] = [
            SumConstraintWithJacobian(bkd, 2, 1.0, INF),
            _sum_at_least_one(bkd),
        ]
        converted = convert_constraints(constraints)
        assert [type(entry) for entry in converted] == [
            NonlinearConstraint,
            LinearConstraint,
        ]
