import numpy as np

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.chained.chained import Chained
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_differential_evolution import (
    ScipyDifferentialEvolution,
)
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import ScipyTrustConstr
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox_benchmarks.functions.algebraic.evutushenko import (
    EvtushenkoNonLinearConstraint,
    EvtushenkoObjective,
)


class TestChainedDifferentialEvolutionTrustConstr:
    def test_search_box_keeps_the_true_bounds_for_refinement(
        self, bkd: Backend[Array]
    ) -> None:
        """Evtushenko's problem in [0, inf)^3: differential evolution
        searches [0, 2]^3, trust-constr refines under the true bounds, to
        the optimum (0, 0, 1)."""
        constraints = (
            EvtushenkoNonLinearConstraint(backend=bkd),
            PyApproxLinearConstraint(
                bkd.ones((1, 3)), bkd.asarray([1.0]), bkd.asarray([1.0]), bkd
            ),
        )
        objective = EvtushenkoObjective(backend=bkd)
        coordinates = BackendCoordinates(bkd)
        chained = Chained(
            ScipyDifferentialEvolution(
                coordinates,
                search_box=bkd.asarray([[0.0, 2.0]] * 3),
                strategy="best1bin",
                maxiter=100,
                popsize=15,
                tol=1e-6,
                mutation=(0.5, 1),
                recombination=0.7,
                polish=False,
                seed=42,
            ),
            ScipyTrustConstr(coordinates, maxiter=100, gtol=1e-15),
        )
        result = chained.minimize(
            Formulation(
                BackendObjective(objective),
                bkd.asarray([[0.0, np.inf]] * 3),
                constraints,
            ),
            Iterate(bkd.asarray([[0.1], [0.7], [0.2]])),
        )
        assert result.success()
        expected = bkd.asarray([[0.0], [0.0], [1.0]])
        bkd.assert_allclose(result.optima(), expected, atol=1e-5)
        bkd.assert_allclose(
            bkd.asarray([result.fun()]), objective(expected)[0], atol=1e-8
        )
        multipliers = result.multipliers()
        assert multipliers is not None and len(multipliers) == 2
