"""ScipySLSQP over points: optima with linear and nonlinear, equality and
inequality, row-wise bounded constraints, SciPy's finite differences when
the objective or a constraint has no jacobian, x-only callbacks, and a
warning for starting multipliers."""

from typing import Generic, List, Sequence

import numpy as np
import pytest

from pyapprox.functions.derivatives import Derivatives
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.run_protocols import ScipyConstraint
from pyapprox.optimization.minimize.scipy.scipy_slsqp import (
    ScipySLSQP,
    _convert_constraints_for_slsqp,
)
from pyapprox.optimization.minimize.scipy.slsqp import ScipySLSQPOptimizer
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    SumConstraint,
    SumConstraintWithJacobian,
)

BOX = [[-5.0, 5.0], [-5.0, 5.0]]
INF = float("inf")


def _solve(
    bkd: Backend[Array],
    objective: QuadraticNoDerivatives[Array],
    x0: List[float],
    constraints: Sequence[ScipyConstraint[Array]] = (),
) -> OptimizerResult[Array]:
    """SLSQP at ftol 1e-12 on ``objective`` over BOX from ``x0``."""
    return ScipySLSQP(BackendCoordinates(bkd), ftol=1e-12).minimize(
        Formulation(BackendObjective(objective), bkd.asarray(BOX), tuple(constraints)),
        Iterate(bkd.asarray([[value] for value in x0])),
    )


class TestScipySLSQP:
    def test_nonlinear_inequality_matches_today(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. x0 + x1 >= 1: optimum (0.5, 0.5).
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[2.0], [2.0]])
        # Today's optimizer infers its array type only from bind().
        today: ScipySLSQPOptimizer[Array] = ScipySLSQPOptimizer(ftol=1e-12)
        old = today.bind(
            QuadraticWithJacobian(bkd, [0.0, 0.0]),
            bounds,
            [SumConstraintWithJacobian(bkd, 2, 1.0, float("inf"))],
        ).minimize(x0)
        new = ScipySLSQP(BackendCoordinates(bkd), ftol=1e-12).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                bounds,
                (SumConstraintWithJacobian(bkd, 2, 1.0, float("inf")),),
            ),
            Iterate(x0),
        )
        assert new.success()
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-12)
        bkd.assert_allclose(new.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-6)

    def test_linear_equality(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. x0 + x1 == 2: optimum (1, 1).
        constraint = PyApproxLinearConstraint(
            bkd.asarray([[1.0, 1.0]]), bkd.asarray([2.0]), bkd.asarray([2.0]), bkd
        )
        result = ScipySLSQP(BackendCoordinates(bkd), ftol=1e-12).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                bkd.asarray(BOX),
                (constraint,),
            ),
            Iterate(bkd.asarray([[2.0], [0.5]])),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-6)

    def test_callback_gets_x_only(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = ScipySLSQP(BackendCoordinates(bkd), ftol=1e-12).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobian(bkd, [1.0, -0.5])),
                bkd.asarray(BOX),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
            callback=recorder,
        )
        infos = recorder.infos
        assert infos and all(info.value is None for info in infos)
        assert [info.nit for info in infos] == list(range(1, len(infos) + 1))
        bkd.assert_allclose(recorder.iterates()[-1], result.optima(), atol=1e-8)

    def test_warns_on_starting_multipliers(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        formulation = Formulation(
            BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
            bkd.asarray(BOX),
            (SumConstraintWithJacobian(bkd, 2, 1.0, float("inf")),),
        )
        start = Iterate(bkd.asarray([[2.0], [2.0]]), (bkd.ones((1, 1)),))
        with pytest.warns(UserWarning, match="multipliers"):
            result = ScipySLSQP(BackendCoordinates(bkd)).minimize(formulation, start)
        assert result.multipliers() is None

    def test_refuses_a_non_constraint(self, numpy_bkd: Backend[Array]) -> None:
        """An objective among the constraints, being neither a linear nor
        a nonlinear constraint, is refused."""
        bkd = numpy_bkd
        with pytest.raises(TypeError, match="NonlinearConstraintProtocol"):
            _solve(
                bkd,
                QuadraticWithJacobian(bkd, [0.0, 0.0]),
                [0.0, 0.0],
                (QuadraticWithJacobian(bkd, [0.0, 0.0]),),  # type: ignore[arg-type]
            )

    def test_value_only_objective(self, bkd: Backend[Array]) -> None:
        # No jacobian: SciPy differences the objective. Optimum (1, -0.5).
        result = _solve(bkd, QuadraticNoDerivatives(bkd, [1.0, -0.5]), [0.0, 0.0])
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [-0.5]]), atol=1e-5)

    def test_nonlinear_inequality_without_jacobian(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. x0 + x1 >= 1, the constraint differenced by SciPy:
        # optimum (0.5, 0.5).
        result = _solve(
            bkd,
            QuadraticWithJacobian(bkd, [0.0, 0.0]),
            [2.0, 2.0],
            (SumConstraint(bkd, 2, 1.0, INF),),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-5)

    def test_nonlinear_equality(self, bkd: Backend[Array]) -> None:
        # min |x|^2 s.t. x0 + x1 == 2: optimum (1, 1).
        constraint = SumConstraintWithJacobian(bkd, 2, 2.0, 2.0)
        result = _solve(
            bkd, QuadraticWithJacobian(bkd, [0.0, 0.0]), [2.0, 0.5], (constraint,)
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-6)
        assert constraint.njacobian_calls > 0


class _SumAndDifference(Generic[Array]):
    """Rows ``x0 + x1`` and ``x0 - x1``, each with its own bounds.

    One function with two rows, computed together, as a constraint whose
    rows share work is; counts how often it is evaluated.
    """

    def __init__(self, bkd: Backend[Array], lb: List[float], ub: List[float]) -> None:
        self._bkd = bkd
        self._lb = bkd.asarray(lb)
        self._ub = bkd.asarray(ub)
        self.ncalls = 0
        self._derivs = Derivatives.first_order(jacobian=self.jacobian)

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 2

    def lb(self) -> Array:
        return self._lb

    def ub(self) -> Array:
        return self._ub

    def __call__(self, samples: Array) -> Array:
        self.ncalls += 1
        return self._bkd.stack((samples[0] + samples[1], samples[0] - samples[1]))

    def jacobian(self, sample: Array) -> Array:
        return self._bkd.asarray([[1.0, 1.0], [1.0, -1.0]])


class TestRowWiseBounds:
    """Every row's finite bound is held, whatever the other rows' are."""

    def test_a_finite_upper_bound_beside_an_infinite_one_is_held(
        self, bkd: Backend[Array]
    ) -> None:
        # min |x - (3, 3)|^2 s.t. x0 + x1 <= 2 and x0 - x1 >= -10:
        # the first row is active, at (1, 1).
        constraint = _SumAndDifference(bkd, [-INF, -10.0], [2.0, INF])
        result = _solve(
            bkd, QuadraticWithJacobian(bkd, [3.0, 3.0]), [0.0, 0.0], (constraint,)
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-6)

    def test_an_equality_row_beside_an_inequality_row_is_held(
        self, bkd: Backend[Array]
    ) -> None:
        # min |x|^2 s.t. x0 + x1 == 2 and x0 - x1 >= 1: both active, at
        # (1.5, 0.5).
        constraint = _SumAndDifference(bkd, [2.0, 1.0], [2.0, INF])
        result = _solve(
            bkd, QuadraticWithJacobian(bkd, [0.0, 0.0]), [2.0, 0.0], (constraint,)
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.5], [0.5]]), atol=1e-6)

    def test_one_constraint_is_one_evaluation_per_point(
        self, bkd: Backend[Array]
    ) -> None:
        """SciPy calls each entry separately, so one entry per constraint."""
        constraint = _SumAndDifference(bkd, [2.0, 1.0], [2.0, INF])
        entries = _convert_constraints_for_slsqp([constraint])
        assert len(entries) == 1
        values = entries[0]["fun"](np.array([1.5, 0.5]))
        assert constraint.ncalls == 1
        # Rows bounded below, then rows bounded above: the equality row
        # appears in both, held as two opposing inequalities.
        bkd.assert_allclose(bkd.asarray(values), bkd.zeros((3,)), atol=1e-15)

    def test_an_all_equality_constraint_stays_an_equality(
        self, bkd: Backend[Array]
    ) -> None:
        constraint = _SumAndDifference(bkd, [2.0, 0.0], [2.0, 0.0])
        (entry,) = _convert_constraints_for_slsqp([constraint])
        assert entry["type"] == "eq"

    def test_a_constraint_with_no_finite_bound_is_refused(
        self, bkd: Backend[Array]
    ) -> None:
        constraint = _SumAndDifference(bkd, [-INF, -INF], [INF, INF])
        with pytest.raises(ValueError, match="no finite bound"):
            _solve(
                bkd, QuadraticWithJacobian(bkd, [0.0, 0.0]), [0.0, 0.0], (constraint,)
            )
