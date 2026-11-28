"""ScipySLSQP over points: today's optima with linear and nonlinear
constraints, x-only callbacks, and a warning for starting multipliers."""

from typing import Generic, List

import pytest

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.run_protocols import IterationInfo
from pyapprox.optimization.minimize.scipy.scipy_slsqp import ScipySLSQP
from pyapprox.optimization.minimize.scipy.slsqp import ScipySLSQPOptimizer
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    QuadraticWithJacobian,
    SumConstraintWithJacobian,
)

BOX = [[-5.0, 5.0], [-5.0, 5.0]]


class Recorder(Generic[Array]):
    """A callback keeping every report."""

    def __init__(self) -> None:
        self.infos: List[IterationInfo[Array]] = []

    def __call__(self, info: IterationInfo[Array]) -> None:
        self.infos.append(info)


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
        recorder: Recorder[Array] = Recorder()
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
        bkd.assert_allclose(infos[-1].x, result.optima(), atol=1e-8)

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
