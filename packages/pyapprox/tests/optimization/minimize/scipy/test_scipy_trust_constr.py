"""ScipyTrustConstr over points: today's optima, Hessian products through
a held point that is reopened after rejected steps, multipliers in the
formulation's order, and its refusals."""

from functools import partial

import numpy as np
import pytest

from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ScipyTrustConstr,
)
from pyapprox.optimization.minimize.scipy.trust_constr import (
    ScipyTrustConstrOptimizer,
)
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    CountingObjective,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    QuadraticWithJacobianAndHVP,
    Rosenbrock,
    StopAt,
    SumConstraint,
    SumConstraintWithJacobian,
    SumConstraintWithJacobianAndWHVP,
    VersionedObjective,
    assert_stops_at,
)

BOX = [[-2.0, 2.0], [-2.0, 2.0]]
INF = float("inf")


class TestScipyTrustConstr:
    def test_matches_todays_optimizer_on_rosenbrock(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[-1.2], [1.0]])
        # Today's optimizer infers its array type only from bind().
        today: ScipyTrustConstrOptimizer[Array] = ScipyTrustConstrOptimizer(
            gtol=1e-10, maxiter=1000
        )
        old = today.bind(Rosenbrock(bkd, 2), bounds).minimize(x0)
        new = ScipyTrustConstr(
            BackendCoordinates(bkd), gtol=1e-10, maxiter=1000
        ).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bounds), Iterate(x0)
        )
        assert new.success()
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-8)
        bkd.assert_allclose(new.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-5)

    def test_reopens_after_rejected_steps(self, bkd: Backend[Array]) -> None:
        """A large first trust region makes trust-constr reject steps and
        keep applying the Hessian at the old iterate while the model has
        moved; the products reopen there instead of reading stale state."""
        objective = VersionedObjective(BackendObjective(Rosenbrock(bkd, 2)), bkd)
        result = ScipyTrustConstr(
            BackendCoordinates(bkd), gtol=1e-10, maxiter=1000, initial_tr_radius=10.0
        ).minimize(
            Formulation(objective, bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        assert objective.reopens > 0
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-5)

    def test_constrained_with_stale_points(self, bkd: Backend[Array]) -> None:
        """Bounds and an inequality: the interior-point path, on a model
        that makes every older point stale."""
        # min |x - (2, 2)|^2 s.t. x0 + x1 <= 1: optimum (0.5, 0.5).
        objective = VersionedObjective(
            BackendObjective(QuadraticWithJacobianAndHVP(bkd, [2.0, 2.0])), bkd
        )
        result = ScipyTrustConstr(
            BackendCoordinates(bkd), gtol=1e-10, initial_tr_radius=10.0
        ).minimize(
            Formulation(
                objective,
                bkd.asarray(BOX),
                (SumConstraintWithJacobian(bkd, 2, -INF, 1.0),),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-5)

    def test_multipliers_in_formulation_order(self, bkd: Backend[Array]) -> None:
        """A nonlinear constraint before a linear one (which SciPy's
        converter would put first): each block belongs to its constraint
        and satisfies stationarity, grad f + sum_i J_i^T v_i = 0."""
        # min |x|^2 s.t. x0 + x1 >= 1 (active) and -10 <= x0 - x1 <= 10.
        nonlinear = SumConstraintWithJacobian(bkd, 2, 1.0, INF)
        linear = PyApproxLinearConstraint(
            bkd.asarray([[1.0, -1.0]]), bkd.asarray([-10.0]), bkd.asarray([10.0]), bkd
        )
        result = ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobianAndHVP(bkd, [0.0, 0.0])),
                bkd.asarray(BOX),
                (nonlinear, linear),
            ),
            # Strictly inside the box: an interior-point start on a bound
            # with keep_feasible makes no progress.
            Iterate(bkd.asarray([[1.5], [1.5]])),
        )
        x = result.optima()
        bkd.assert_allclose(x, bkd.asarray([[0.5], [0.5]]), atol=1e-5)
        multipliers = result.multipliers()
        assert multipliers is not None and len(multipliers) == 2
        assert multipliers[0].shape == (1, 1) and multipliers[1].shape == (1, 1)
        stationarity = (
            2.0 * x
            + bkd.ones((2, 1)) * multipliers[0][0, 0]
            + bkd.asarray([[1.0], [-1.0]]) * multipliers[1][0, 0]
        )
        bkd.assert_allclose(stationarity, bkd.zeros((2, 1)), atol=1e-5)
        bkd.assert_allclose(multipliers[1], bkd.zeros((1, 1)), atol=1e-5)

    def test_without_hvp_opens_no_hessian_points(self, bkd: Backend[Array]) -> None:
        """Points without Hessian products: the adapter passes hess=None
        (SciPy then approximates the Hessian itself) and every point it
        opens asks for the value and gradient only."""
        counting = CountingObjective(
            BackendObjective(QuadraticWithJacobian(bkd, [1.0, -0.5]))
        )
        result = ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
            Formulation(counting, bkd.asarray(BOX)),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        assert counting.opened and set(counting.opened) == {Needs(gradient=True)}
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [-0.5]]), atol=1e-5)
        assert result.multipliers() is None

    def test_with_hvp_opens_hessian_points(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        counting = CountingObjective(BackendObjective(Rosenbrock(bkd, 2)))
        ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
            Formulation(counting, bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        assert Needs(value=False, hvp=True) in counting.opened

    def test_hessian_products_get_floats(self, bkd: Backend[Array]) -> None:
        """trust-constr probes its Hessian with an int8 vector; the
        objective receives it in the backend's float dtype."""
        quadratic = QuadraticWithJacobianAndHVP(bkd, [1.0, -0.5])
        result = ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
            Formulation(BackendObjective(quadratic)), Iterate(bkd.zeros((2, 1)))
        )
        assert quadratic.nhvp_calls > 0 and quadratic.foreign_vec_dtypes == []
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [-0.5]]), atol=1e-6)

    def test_callback_gets_library_iterates(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
            callback=recorder,
        )
        infos = recorder.infos
        assert [info.nit for info in infos] == list(range(1, len(infos) + 1))
        bkd.assert_allclose(recorder.iterates()[-1], result.optima(), rtol=1e-12)

    def test_warns_on_starting_multipliers(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        formulation = Formulation(
            BackendObjective(QuadraticWithJacobianAndHVP(bkd, [0.0, 0.0])),
            bkd.asarray(BOX),
            (SumConstraintWithJacobian(bkd, 2, 1.0, INF),),
        )
        start = Iterate(bkd.asarray([[2.0], [2.0]]), (bkd.ones((1, 1)),))
        with pytest.warns(UserWarning, match="multipliers"):
            ScipyTrustConstr(BackendCoordinates(bkd)).minimize(formulation, start)

    def test_refuses_inverted_bounds(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="exceeds"):
            ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
                Formulation(
                    BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                    bkd.asarray([[1.0, -1.0], [-1.0, 1.0]]),
                ),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )

    def test_refuses_a_non_constraint(self, numpy_bkd: Backend[Array]) -> None:
        """An objective among the constraints, being neither a linear nor
        a nonlinear constraint, is refused."""
        bkd = numpy_bkd
        with pytest.raises(TypeError, match="NonlinearConstraintProtocol"):
            ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
                Formulation(
                    BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                    bkd.asarray(BOX),
                    (QuadraticWithJacobian(bkd, [0.0, 0.0]),),  # type: ignore[arg-type]
                ),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )

    def test_value_only_objective(self, bkd: Backend[Array]) -> None:
        """With no gradient, SciPy differences the value and approximates
        the Hessian by BFGS: |x - (1, 1)|^2 reaches (1, 1)."""
        result = ScipyTrustConstr(BackendCoordinates(bkd)).minimize(
            Formulation(
                BackendObjective(QuadraticNoDerivatives(bkd, [1.0, 1.0])),
                bkd.asarray(BOX),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-4)

    def test_constraint_without_jacobian(self, bkd: Backend[Array]) -> None:
        """A value-only constraint is differenced too: min |x - (2, 2)|^2
        s.t. x0 + x1 <= 1 reaches (0.5, 0.5)."""
        result = ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobianAndHVP(bkd, [2.0, 2.0])),
                bkd.asarray(BOX),
                (SumConstraint(bkd, 2, -INF, 1.0),),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-4)

    def test_passes_the_constraint_whvp_as_its_hessian(
        self, bkd: Backend[Array]
    ) -> None:
        """A constraint with a weighted Hessian-vector product hands it to
        SciPy, which calls it with the backend's dtype."""
        constraint = SumConstraintWithJacobianAndWHVP(bkd, 2, -INF, 1.0)
        result = ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobianAndHVP(bkd, [2.0, 2.0])),
                bkd.asarray(BOX),
                (constraint,),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        assert constraint.nwhvp_calls > 0
        assert constraint.foreign_dtypes == []
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-5)


class TestScipyTrustConstrStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        start = Iterate(bkd.asarray([[-1.2], [1.0]]))
        run = partial(
            ScipyTrustConstr(BackendCoordinates(bkd)).minimize,
            Formulation(BackendObjective(Rosenbrock(bkd, 2))),
            start,
        )
        infos = assert_stops_at(run, 4)
        last = infos[-1].x
        assert last is not None
        stop: StopAt[Array] = StopAt(4)
        bkd.assert_allclose(run(stop=stop).optima(), last)


class TestBackendCoordinates:
    """SciPy's coordinates enter the backend in its configured dtype."""

    @pytest.mark.parametrize("dtype", ["float64", "int8"])
    def test_from_numpy_lands_on_the_configured_dtype(
        self, config_bkd: Backend[Array], dtype: str
    ) -> None:
        """A float64 iterate and trust-constr's int8 probe both arrive in
        the backend's real dtype on its device, as a copy SciPy cannot
        overwrite."""
        coordinates = BackendCoordinates(config_bkd)
        buffer = np.array([1, -2, 3], dtype=dtype)
        column = coordinates.from_numpy(buffer)
        assert column.dtype == config_bkd.real_dtype()
        buffer[0] = 7
        config_bkd.assert_allclose(
            column, config_bkd.asarray([[1.0], [-2.0], [3.0]]), rtol=0.0
        )
