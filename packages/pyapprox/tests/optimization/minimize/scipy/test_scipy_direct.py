"""Tests of ScipyDirect over formulations."""

import pytest

from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.direct import ScipyDirectOptimizer
from pyapprox.optimization.minimize.scipy.scipy_direct import ScipyDirect
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    CountingObjective,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    SumConstraint,
)

BOX = [[-5.0, 5.0], [-5.0, 5.0]]
CENTER = [1.0, -0.5]


def _objective(bkd: Backend[Array]) -> BackendObjective[Array]:
    return BackendObjective(QuadraticNoDerivatives(bkd, CENTER))


class TestScipyDirect:
    def test_matches_todays_optimizer(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray(BOX)
        old = (
            ScipyDirectOptimizer[Array](maxfun=4000)
            .bind(QuadraticNoDerivatives(bkd, CENTER), bounds)
            .minimize(bkd.zeros((2, 1)))
        )
        new = ScipyDirect(BackendCoordinates(bkd), maxfun=4000).minimize(
            Formulation(_objective(bkd), bounds), Iterate(bkd.zeros((2, 1)))
        )
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-12)
        bkd.assert_allclose(new.optima(), bkd.asarray(CENTER)[:, None], atol=1e-2)

    def test_start_is_not_used(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        direct = ScipyDirect(BackendCoordinates(bkd), maxfun=500)
        formulation = Formulation(_objective(bkd), bkd.asarray(BOX))
        first = direct.minimize(formulation, Iterate(bkd.zeros((2, 1))))
        second = direct.minimize(formulation, Iterate(bkd.asarray([[4.0], [-4.0]])))
        bkd.assert_allclose(first.optima(), second.optima(), rtol=0.0, atol=0.0)

    def test_opens_value_only_points(self, numpy_bkd: Backend[Array]) -> None:
        """The objective has a gradient; DIRECT never asks for it."""
        bkd = numpy_bkd
        objective = CountingObjective(
            BackendObjective(QuadraticWithJacobian(bkd, CENTER))
        )
        ScipyDirect(BackendCoordinates(bkd), maxfun=100).minimize(
            Formulation(objective, bkd.asarray(BOX)), Iterate(bkd.zeros((2, 1)))
        )
        assert objective.opened and set(objective.opened) == {Needs()}

    def test_search_box_for_unbounded_variables(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = ScipyDirect(
            BackendCoordinates(bkd), search_box=bkd.asarray(BOX), maxfun=4000
        ).minimize(
            Formulation(_objective(bkd)), Iterate(bkd.zeros((2, 1))), callback=recorder
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-2)
        assert [info.nit for info in recorder.infos] == list(
            range(1, len(recorder.infos) + 1)
        )
        assert recorder.infos and len(recorder.iterates()) == len(recorder.infos)

    def test_refuses_infinite_bounds_without_a_box(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="give search_box"):
            ScipyDirect(BackendCoordinates(bkd)).minimize(
                Formulation(_objective(bkd)), Iterate(bkd.zeros((2, 1)))
            )

    def test_refuses_constraints(self, numpy_bkd: Backend[Array]) -> None:
        """An untyped caller's constraints are refused at run time (mypy
        refuses them from typed callers): accepting one DIRECT cannot hold
        would return an unconstrained optimum with nothing to say so."""
        bkd = numpy_bkd
        formulation = Formulation(
            _objective(bkd), bkd.asarray(BOX), (SumConstraint(bkd, 2, 1.0, 2.0),)
        )
        with pytest.raises(ValueError, match="box bounds only"):
            ScipyDirect(BackendCoordinates(bkd)).minimize(
                formulation,  # type: ignore[arg-type]
                Iterate(bkd.zeros((2, 1))),
            )
