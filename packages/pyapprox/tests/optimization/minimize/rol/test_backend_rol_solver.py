"""BackendRolSolver and BackendRolObjective: today's optima, points held by
ROL's update types, ROL's finite-difference defaults where the objective
gives no derivative, ROL's exit status and iterations, and the refusals."""

from functools import partial
from typing import List

import pytest

pytest.importorskip("pyrol")

import pyrol  # noqa: E402
from pyrol.pyrol.ROL import UpdateType  # noqa: E402

from pyapprox.functions.needs import Needs  # noqa: E402
from pyapprox.optimization.backend_objective import BackendObjective  # noqa: E402
from pyapprox.optimization.formulation import Formulation  # noqa: E402
from pyapprox.optimization.iterate import Iterate  # noqa: E402
from pyapprox.optimization.minimize.rol.rol_objective import (  # noqa: E402
    BackendRolObjective,
)
from pyapprox.optimization.minimize.rol.rol_optimizer import (  # noqa: E402
    ROLOptimizer,
)
from pyapprox.optimization.minimize.rol.rol_solver import (  # noqa: E402
    BackendRolSolver,
)
from pyapprox.optimization.minimize.rol.rol_vector import (  # noqa: E402
    RolStdVector,
    RolVectors,
)
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402
from tests._helpers.optimizer_fixtures import (
    # noqa: E402
    CallbackRecorder,
    CountingObjective,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    Rosenbrock,
    StopAt,
    VersionedObjective,
    assert_stops_at,
)

BOX = [[-2.0, 2.0], [-2.0, 2.0]]
CENTER = [1.0, 2.0, -0.5]


def _params(step: str = "", iteration_limit: int = 0) -> pyrol.ParameterList:
    params = BackendRolSolver.default_parameters()
    if step:
        params["Step"]["Type"] = step
    if iteration_limit:
        params["Status Test"] = pyrol.ParameterList()
        params["Status Test"]["Iteration Limit"] = iteration_limit
    return params


def _column(bkd: Backend[Array], entries: List[float]) -> RolStdVector:
    return RolVectors(bkd).vector(bkd.asarray([[e] for e in entries]))


class TestBackendRolSolver:
    def test_matches_todays_optimizer_on_bounded_rosenbrock(
        self, bkd: Backend[Array]
    ) -> None:
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[-1.2], [1.0]])
        old = ROLOptimizer(objective=Rosenbrock(bkd, 2), bounds=bounds).minimize(x0)
        new = BackendRolSolver(bkd).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bounds), Iterate(x0)
        )
        assert new.success()
        bkd.assert_allclose(new.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-6)
        bkd.assert_allclose(new.optima(), old.optima(), atol=1e-6)

    def test_unconstrained_reports_rols_state(self, bkd: Backend[Array]) -> None:
        objective = Rosenbrock(bkd, 2)
        result = BackendRolSolver(bkd).minimize(
            Formulation(BackendObjective(objective)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        assert result.success() and result.nit() > 0
        assert "Converged" in result.message()
        x = result.optima()
        bkd.assert_allclose(x, bkd.asarray([[1.0], [1.0]]), atol=1e-6)
        # ROL's value is the objective at the returned iterate.
        bkd.assert_allclose(
            bkd.asarray([result.fun()]), objective(x)[0], rtol=1e-12, atol=1e-14
        )

    def test_gradient_without_hvp_uses_rols_finite_differences(
        self, bkd: Backend[Array]
    ) -> None:
        """The Hessian product comes from ROL's finite difference of the
        objective's gradient."""
        result = BackendRolSolver(bkd).minimize(
            Formulation(BackendObjective(QuadraticWithJacobian(bkd, CENTER))),
            Iterate(bkd.zeros((3, 1))),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-6)

    def test_value_only_runs_on_rols_gradient_under_a_secant_step(
        self, bkd: Backend[Array]
    ) -> None:
        """A line search (limited-memory BFGS) never applies the Hessian;
        the gradient is ROL's finite difference, reached without recursing
        into the adapter's own gradient."""
        result = BackendRolSolver(bkd, parameters=_params("Line Search")).minimize(
            Formulation(BackendObjective(QuadraticNoDerivatives(bkd, CENTER))),
            Iterate(bkd.zeros((3, 1))),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-4)

    def test_value_only_refuses_a_hessian_product(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        """A trust region with truncated CG (today's optimizer's default,
        which stops at (1, 1.25, -1.25) here and reports success) applies
        the Hessian; ROL's own default (dogleg) does not."""
        bkd = numpy_bkd
        params = _params("Trust Region")
        params["Step"]["Trust Region"] = pyrol.ParameterList()
        params["Step"]["Trust Region"]["Subproblem Solver"] = "Truncated CG"
        with pytest.raises(ValueError, match="neither a gradient nor Hessian"):
            BackendRolSolver(bkd, parameters=params).minimize(
                Formulation(BackendObjective(QuadraticNoDerivatives(bkd, CENTER))),
                Iterate(bkd.zeros((3, 1))),
            )

    def test_stale_points_reach_the_optimum(self, bkd: Backend[Array]) -> None:
        """Every point opened moves the model, so held points go stale and
        are reopened at their own iterate."""
        objective = VersionedObjective(BackendObjective(Rosenbrock(bkd, 2)), bkd)
        result = BackendRolSolver(bkd).minimize(
            Formulation(objective, bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-6)

    def test_iteration_limit_is_not_success(self, bkd: Backend[Array]) -> None:
        result = BackendRolSolver(bkd, parameters=_params(iteration_limit=2)).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2))),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        assert not result.success()
        assert result.nit() == 2
        assert "Iteration Limit" in result.message()

    def test_callback_gets_rols_iterations(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
            callback=recorder,
        )
        infos = recorder.infos
        assert [info.nit for info in infos] == list(range(1, result.nit() + 1))
        bkd.assert_allclose(recorder.iterates()[-1], result.optima(), rtol=1e-12)
        last = infos[-1].value
        assert last is not None
        bkd.assert_allclose(bkd.asarray([last]), bkd.asarray([result.fun()]))

    def test_refuses_inexact_parameters(self, numpy_bkd: Backend[Array]) -> None:
        params = _params()
        params["General"]["Inexact Gradient"] = True
        with pytest.raises(ValueError, match="Inexact Gradient"):
            BackendRolSolver(numpy_bkd, parameters=params)

    @pytest.mark.parametrize("step", ["Augmented Lagrangian", "Nonsense"])
    def test_refuses_a_step_rol_would_ignore(
        self, numpy_bkd: Backend[Array], step: str
    ) -> None:
        """ROL runs its default algorithm, silently, for these."""
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="not one ROL runs"):
            BackendRolSolver(bkd, parameters=_params(step)).minimize(
                Formulation(BackendObjective(Rosenbrock(bkd, 2)), bkd.asarray(BOX)),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )

    def test_refuses_inverted_bounds(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="exceeds"):
            BackendRolSolver(bkd).minimize(
                Formulation(
                    BackendObjective(Rosenbrock(bkd, 2)),
                    bkd.asarray([[1.0, -1.0], [-1.0, 1.0]]),
                ),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )


class TestBackendRolObjective:
    """ROL's update calls driven directly, in the orders a run sends them."""

    def _objective(
        self, bkd: Backend[Array]
    ) -> "tuple[BackendRolObjective[Array], CountingObjective[Array]]":
        counting = CountingObjective(
            BackendObjective(QuadraticWithJacobian(bkd, [0.0]))
        )
        return BackendRolObjective(counting, bkd), counting

    def _value(
        self, bkd: Backend[Array], objective: BackendRolObjective[Array]
    ) -> float:
        # The vector passed with an evaluation is not read when a point is held.
        return objective.value(_column(bkd, [99.0]), 0.0)

    def test_accept_opens_no_point(self, bkd: Backend[Array]) -> None:
        objective, counting = self._objective(bkd)
        objective.update(_column(bkd, [1.0]), UpdateType.Initial, 0)
        objective.update(_column(bkd, [2.0]), UpdateType.Trial, 1)
        objective.update(_column(bkd, [2.0]), UpdateType.Accept, 1)
        bkd.assert_allclose(
            bkd.asarray([self._value(bkd, objective)]), bkd.asarray([4.0])
        )
        assert len(counting.opened) == 2
        assert set(counting.opened) == {Needs(gradient=True)}

    def test_revert_after_temps_restores_the_point_before_them(
        self, bkd: Backend[Array]
    ) -> None:
        """A finite-difference run of Temps inside a trial step ends with a
        Revert back to the trial point, not the accepted one."""
        objective, _ = self._objective(bkd)
        objective.update(_column(bkd, [1.0]), UpdateType.Initial, 0)
        objective.update(_column(bkd, [2.0]), UpdateType.Trial, 1)
        objective.update(_column(bkd, [3.0]), UpdateType.Temp, 1)
        objective.update(_column(bkd, [4.0]), UpdateType.Temp, 1)
        bkd.assert_allclose(
            bkd.asarray([self._value(bkd, objective)]), bkd.asarray([16.0])
        )
        objective.update(_column(bkd, [2.0]), UpdateType.Revert, 1)
        bkd.assert_allclose(
            bkd.asarray([self._value(bkd, objective)]), bkd.asarray([4.0])
        )

    def test_revert_without_temps_restores_the_accepted_point(
        self, bkd: Backend[Array]
    ) -> None:
        """A rejected trust-region step."""
        objective, _ = self._objective(bkd)
        objective.update(_column(bkd, [1.0]), UpdateType.Initial, 0)
        objective.update(_column(bkd, [2.0]), UpdateType.Trial, 1)
        objective.update(_column(bkd, [1.0]), UpdateType.Revert, 1)
        bkd.assert_allclose(
            bkd.asarray([self._value(bkd, objective)]), bkd.asarray([1.0])
        )

    def test_temp_before_any_point(self, bkd: Backend[Array]) -> None:
        """ROL's derivative checks send Temps before any Initial; a Revert
        then leaves no point, and the next evaluation opens one at its own
        vector."""
        objective, _ = self._objective(bkd)
        objective.update(_column(bkd, [3.0]), UpdateType.Temp, 0)
        bkd.assert_allclose(
            bkd.asarray([self._value(bkd, objective)]), bkd.asarray([9.0])
        )
        objective.update(_column(bkd, [3.0]), UpdateType.Revert, 0)
        bkd.assert_allclose(
            bkd.asarray([objective.value(_column(bkd, [5.0]), 0.0)]),
            bkd.asarray([25.0]),
        )

    def test_gradient_without_a_jacobian_is_rols_finite_difference(
        self, bkd: Backend[Array]
    ) -> None:
        """The base call reaches ROL's C++ default only from the override's
        own frame; moved into a helper it recurses."""
        objective = BackendRolObjective(
            BackendObjective(QuadraticNoDerivatives(bkd, [1.0, -1.0])), bkd
        )
        x = _column(bkd, [0.0, 0.0])
        objective.update(x, UpdateType.Initial, 0)
        g = x.clone()
        objective.gradient(g, x, 1e-8)
        bkd.assert_allclose(
            RolVectors(bkd).column(g), bkd.asarray([[-2.0], [2.0]]), atol=1e-5
        )

    def test_refuses_the_legacy_boolean_update(self, numpy_bkd: Backend[Array]) -> None:
        objective, _ = self._objective(numpy_bkd)
        with pytest.raises(TypeError, match="UpdateType"):
            objective.update(
                _column(numpy_bkd, [1.0]),
                True,  # type: ignore[arg-type]
                0,
            )


class TestBackendRolSolverStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        start = Iterate(bkd.asarray([[-1.2], [1.0]]))
        run = partial(
            BackendRolSolver(bkd, parameters=_params()).minimize,
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bkd.asarray(BOX)),
            start,
        )
        infos = assert_stops_at(run, 4)
        last = infos[-1].x
        assert last is not None
        stop: StopAt[Array] = StopAt(4)
        bkd.assert_allclose(run(stop=stop).optima(), last)


def _bounded_rosenbrock(
    bkd: Backend[Array], nvars: int
) -> "tuple[Formulation[Array, Array], Iterate[Array]]":
    x0 = bkd.asarray([[-1.2 if i % 2 == 0 else 1.0] for i in range(nvars)])
    formulation = Formulation(
        BackendObjective(Rosenbrock(bkd, nvars)), bkd.asarray([[-2.0, 2.0]] * nvars)
    )
    return formulation, Iterate(x0)


class TestBackendRolSolverOnRolsVectors:
    """ROL runs on its own C++ vectors in doubles; backend columns exist
    only at evaluations, callbacks and the result."""

    def test_columns_in_the_configured_dtype(self, config_bkd: Backend[Array]) -> None:
        """Bounded Rosenbrock, n = 2: the optimum and every reported iterate
        are columns of the backend's dtype. ROL's double iterate meets the
        objective's single-precision gradient, so the optimum is checked to
        1e-3."""
        bkd = config_bkd
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        formulation, start = _bounded_rosenbrock(bkd, 2)
        result = BackendRolSolver(bkd).minimize(formulation, start, callback=recorder)
        assert result.optima().dtype == bkd.real_dtype()
        iterates = recorder.iterates()
        assert iterates and all(x.dtype == bkd.real_dtype() for x in iterates)
        bkd.assert_allclose(result.optima(), bkd.ones((2, 1)), atol=1e-3)

    def test_torch_runs_rols_arithmetic_as_numpy(
        self, numpy_bkd: Backend[Array], torch_bkd: Backend[Array]
    ) -> None:
        """Bounded Rosenbrock, n = 10 (31 iterations, to the local minimum
        near x_1 = -1): ROL's arithmetic is the same C++ for both, so only
        the objective's backend differs, and every iterate agrees."""

        def run(bkd: Backend[Array]) -> "tuple[List[Array], Array, int]":
            recorder: CallbackRecorder[Array] = CallbackRecorder()
            formulation, start = _bounded_rosenbrock(bkd, 10)
            result = BackendRolSolver(bkd).minimize(
                formulation, start, callback=recorder
            )
            assert result.success()
            return recorder.iterates(), result.optima(), result.nit()

        np_iterates, np_x, np_nit = run(numpy_bkd)
        torch_iterates, torch_x, torch_nit = run(torch_bkd)
        assert np_nit == torch_nit == 31
        assert len(np_iterates) == len(torch_iterates)
        bkd = numpy_bkd
        for np_iterate, torch_iterate in zip(
            np_iterates + [np_x], torch_iterates + [torch_x]
        ):
            bkd.assert_allclose(
                bkd.asarray(torch_bkd.to_numpy(torch_iterate)), np_iterate, rtol=1e-12
            )
