"""Tests of BackendRolInexactTrustRegion over inexact objectives."""

from functools import partial
from typing import Callable

import pytest

pytest.importorskip("pyrol")

import pyrol  # noqa: E402

from pyapprox.optimization.backend_inexact_objective import (  # noqa: E402
    BackendInexactObjective,
)
from pyapprox.optimization.backend_objective import BackendObjective  # noqa: E402
from pyapprox.optimization.formulation import Formulation  # noqa: E402
from pyapprox.optimization.iterate import Iterate  # noqa: E402
from pyapprox.optimization.minimize.rol.rol_inexact_solver import (  # noqa: E402
    BackendRolInexactTrustRegion,
)
from pyapprox.optimization.minimize.rol.rol_solver import (  # noqa: E402
    BackendRolSolver,
)
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402
from tests._helpers.optimizer_fixtures import (
    # noqa: E402
    CallbackRecorder,
    InexactQuadratic,
    QuadraticWithJacobian,
    SumConstraint,
    assert_stops_at,
)

CENTER = [1.0, 2.0, -0.5]
BOX = [[-2.0, 2.0], [-2.0, 1.5], [-2.0, 2.0]]


def _model(params: pyrol.ParameterList, model: str) -> pyrol.ParameterList:
    params["Step"] = pyrol.ParameterList()
    params["Step"]["Trust Region"] = pyrol.ParameterList()
    params["Step"]["Trust Region"]["Subproblem Model"] = model
    return params


class TestBackendRolInexactTrustRegion:
    def test_unconstrained_from_the_origin(self, bkd: Backend[Array]) -> None:
        """At x0 = 0 ROL's own radius would be 0 and so its first gradient
        tolerance; the solver's initial radius keeps every tolerance
        positive, and they tighten as the run converges."""
        quadratic = InexactQuadratic(bkd, CENTER)
        result = BackendRolInexactTrustRegion(bkd).minimize(
            Formulation(BackendInexactObjective(quadratic)), Iterate(bkd.zeros((3, 1)))
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-5)
        assert min(quadratic.gradient_tols) > 0.0
        assert min(quadratic.gradient_tols) < 1e-4
        assert min(quadratic.value_tols) < 1e-4

    @pytest.mark.parametrize("model", ["Lin-More", "SPG"])
    def test_bounds(self, bkd: Backend[Array], model: str) -> None:
        """ROL's bound-constrained trust region (default parameters with
        bounds: tolerance -0.1 without the solver's radius) reaches the
        optimum on the active bound x_1 = 1.5."""
        quadratic = InexactQuadratic(bkd, CENTER)
        params = _model(BackendRolSolver.default_parameters(), model)
        result = BackendRolInexactTrustRegion(bkd, parameters=params).minimize(
            Formulation(BackendInexactObjective(quadratic), bkd.asarray(BOX)),
            Iterate(bkd.zeros((3, 1))),
        )
        assert result.success()
        bkd.assert_allclose(
            result.optima(), bkd.asarray([[1.0], [1.5], [-0.5]]), atol=1e-5
        )
        assert min(quadratic.gradient_tols) > 0.0

    def test_columns_in_the_configured_dtype(self, config_bkd: Backend[Array]) -> None:
        """ROL runs on its own double vectors; the optimum and every
        reported iterate are columns of the backend's dtype (checked to
        1e-4 for single-precision evaluations)."""
        bkd = config_bkd
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolInexactTrustRegion(bkd).minimize(
            Formulation(
                BackendInexactObjective(InexactQuadratic(bkd, CENTER)),
                bkd.asarray(BOX),
            ),
            Iterate(bkd.zeros((3, 1))),
            callback=recorder,
        )
        assert result.optima().dtype == bkd.real_dtype()
        assert all(x.dtype == bkd.real_dtype() for x in recorder.iterates())
        bkd.assert_allclose(
            result.optima(), bkd.asarray([[1.0], [1.5], [-0.5]]), atol=1e-4
        )

    def test_refuses_a_value_only_suite(self, numpy_bkd: Backend[Array]) -> None:
        """ROL's finite-difference gradient of inexact values is unusable
        (probed: iteration limit, 0.75 from the optimum)."""
        bkd = numpy_bkd
        quadratic = InexactQuadratic(bkd, CENTER, with_jacobian=False)
        with pytest.raises(ValueError, match="no gradient"):
            BackendRolInexactTrustRegion(bkd).minimize(
                Formulation(BackendInexactObjective(quadratic)),
                Iterate(bkd.zeros((3, 1))),
            )

    def test_callback_gets_rols_iterations(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolInexactTrustRegion(bkd).minimize(
            Formulation(BackendInexactObjective(InexactQuadratic(bkd, CENTER))),
            Iterate(bkd.zeros((3, 1))),
            callback=recorder,
        )
        assert [info.nit for info in recorder.infos] == list(range(1, result.nit() + 1))
        bkd.assert_allclose(recorder.iterates()[-1], result.optima(), rtol=1e-12)

    def test_parameters_are_copied(self, numpy_bkd: Backend[Array]) -> None:
        params = BackendRolSolver.default_parameters()
        solver = BackendRolInexactTrustRegion(numpy_bkd, parameters=params)
        assert not params["General"].isParameter("Inexact Gradient")
        assert not params.isSublist("Step") or not params["Step"].isParameter("Type")
        used = solver.parameters()
        assert used["General"]["Inexact Gradient"] is True
        assert used["Step"]["Type"] == "Trust Region"
        assert used["Step"]["Trust Region"]["Initial Radius"] == 1.0
        gradient = used["Step"]["Trust Region"]["Inexact"]["Gradient"]
        assert gradient["Tolerance Scaling"] == 0.1

    def test_refuses_an_exact_objective(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(TypeError, match="InexactPointObjectiveProtocol"):
            BackendRolInexactTrustRegion(bkd).minimize(
                Formulation(BackendObjective(QuadraticWithJacobian(bkd, CENTER))),
                Iterate(bkd.zeros((3, 1))),
            )

    def test_refuses_constraints(self, numpy_bkd: Backend[Array]) -> None:
        """An untyped caller's constraints are refused at run time (mypy
        refuses them from typed callers)."""
        bkd = numpy_bkd
        formulation = Formulation(
            BackendInexactObjective(InexactQuadratic(bkd, CENTER)),
            constraints=(SumConstraint(bkd, 3, 1.0, 1.0),),
        )
        with pytest.raises(ValueError, match="box bounds only"):
            BackendRolInexactTrustRegion(bkd).minimize(
                formulation,  # type: ignore[arg-type]
                Iterate(bkd.zeros((3, 1))),
            )

    @pytest.mark.parametrize(
        "edit, match",
        [
            (lambda p: p["General"].__setitem__("Inexact Gradient", False), "off"),
            (lambda p: _step(p).__setitem__("Type", "Line Search"), "trust region"),
            (lambda p: _inexact(p).__setitem__("Tolerance Scaling", 0.5), "scaling"),
            (lambda p: _region(p).__setitem__("Initial Radius", -1.0), "positive"),
            (
                lambda p: _region(p).__setitem__("Subproblem Model", "Kelley-Sachs"),
                "exactly",
            ),
            (
                lambda p: _region(p).__setitem__("Subproblem Model", "Nonsense"),
                "exactly",
            ),
        ],
    )
    def test_refuses_parameters(
        self,
        numpy_bkd: Backend[Array],
        edit: Callable[[pyrol.ParameterList], None],
        match: str,
    ) -> None:
        params = BackendRolSolver.default_parameters()
        edit(params)
        with pytest.raises(ValueError, match=match):
            BackendRolInexactTrustRegion(numpy_bkd, parameters=params)

    @pytest.mark.parametrize("option", ["tolerance_scaling", "initial_radius"])
    def test_refuses_non_positive_options(
        self, numpy_bkd: Backend[Array], option: str
    ) -> None:
        with pytest.raises(ValueError, match=option):
            if option == "tolerance_scaling":
                BackendRolInexactTrustRegion(numpy_bkd, tolerance_scaling=0.0)
            else:
                BackendRolInexactTrustRegion(numpy_bkd, initial_radius=0.0)


def _sublist(params: pyrol.ParameterList, name: str) -> pyrol.ParameterList:
    if not params.isSublist(name):
        params[name] = pyrol.ParameterList()
    sub: pyrol.ParameterList = params[name]
    return sub


def _step(params: pyrol.ParameterList) -> pyrol.ParameterList:
    return _sublist(params, "Step")


def _region(params: pyrol.ParameterList) -> pyrol.ParameterList:
    return _sublist(_step(params), "Trust Region")


def _inexact(params: pyrol.ParameterList) -> pyrol.ParameterList:
    return _sublist(_sublist(_region(params), "Inexact"), "Gradient")


class TestBackendRolInexactTrustRegionStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        quadratic = InexactQuadratic(bkd, CENTER)
        run = partial(
            BackendRolInexactTrustRegion(bkd).minimize,
            Formulation(BackendInexactObjective(quadratic)),
            Iterate(bkd.zeros((3, 1))),
        )
        assert_stops_at(run, 2)
