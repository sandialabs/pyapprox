import numpy as np
import pytest

from pyapprox.util.optional_deps import package_available

if not package_available("pyrol"):
    pytest.skip("pyrol not installed", allow_module_level=True)

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.rol.rol_solver import BackendRolSolver
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox_benchmarks.functions.algebraic.evutushenko import (
    EvtushenkoNonLinearConstraint,
    EvtushenkoObjective,
)


class TestBackendRolSolverEvtushenko:
    def test_nonlinear_inequality_linear_equality_and_bounds(
        self, bkd: Backend[Array]
    ) -> None:
        """Evtushenko's problem in [0, inf)^3 under ROL's defaults reaches
        (0, 0, 1) to 4e-4, feasibly."""
        nonlinear = EvtushenkoNonLinearConstraint(backend=bkd)
        linear = PyApproxLinearConstraint(
            bkd.ones((1, 3)), bkd.asarray([1.0]), bkd.asarray([1.0]), bkd
        )
        objective = EvtushenkoObjective(backend=bkd)
        result = BackendRolSolver(bkd).minimize(
            Formulation(
                BackendObjective(objective),
                bkd.asarray([[0.0, np.inf]] * 3),
                (nonlinear, linear),
            ),
            Iterate(bkd.asarray([[0.1], [0.7], [0.2]])),
        )
        assert result.success()
        x = result.optima()
        bkd.assert_allclose(x, bkd.asarray([[0.0], [0.0], [1.0]]), atol=4e-4)
        value = nonlinear(x)
        assert bkd.to_bool(bkd.all(value >= nonlinear.lb() - 1e-8))
        bkd.assert_allclose(bkd.ones((1, 3)) @ x, bkd.asarray([[1.0]]), atol=1e-6)
        bkd.assert_allclose(
            bkd.asarray([result.fun()]),
            bkd.asarray([objective(bkd.asarray([[0.0], [0.0], [1.0]]))[0, 0]]),
            atol=1e-4,
        )
