"""Tests of ScipyDifferentialEvolution over formulations."""

from functools import partial
from typing import Optional

import pytest

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.diffevol import (
    ScipyDifferentialEvolutionOptimizer,
)
from pyapprox.optimization.minimize.scipy.scipy_differential_evolution import (
    ScipyDifferentialEvolution,
)
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    QuadraticNoDerivatives,
    SumConstraint,
    assert_stops_at,
)

BOX = [[-5.0, 5.0], [-5.0, 5.0]]
CENTER = [1.0, -0.5]


def _objective(bkd: Backend[Array]) -> BackendObjective[Array]:
    return BackendObjective(QuadraticNoDerivatives(bkd, CENTER))


def _de(
    bkd: Backend[Array],
    *,
    maxiter: Optional[int] = None,
    search_box: Optional[Array] = None,
) -> ScipyDifferentialEvolution[Array]:
    return ScipyDifferentialEvolution(
        BackendCoordinates(bkd),
        search_box=search_box,
        maxiter=maxiter,
        seed=42,
        polish=False,
    )


class TestScipyDifferentialEvolution:
    def test_matches_todays_optimizer(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[1.0], [1.0]])
        old = (
            ScipyDifferentialEvolutionOptimizer[Array](maxiter=100, seed=42)
            .bind(QuadraticNoDerivatives(bkd, CENTER), bounds)
            .minimize(x0)
        )
        new = _de(bkd, maxiter=100).minimize(
            Formulation(_objective(bkd), bounds), Iterate(x0)
        )
        assert new.success()
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-12)
        bkd.assert_allclose(new.optima(), bkd.asarray(CENTER)[:, None], atol=1e-3)

    def test_constrained_matches_todays_optimizer(self, bkd: Backend[Array]) -> None:
        """min |x - (1, 1)|^2 subject to x_0 + x_1 <= 1: optimum (0.5, 0.5)."""
        bounds = bkd.asarray(BOX)
        x0 = bkd.zeros((2, 1))
        constraint = SumConstraint(bkd, 2, -10.0, 1.0)
        old = (
            ScipyDifferentialEvolutionOptimizer[Array](
                maxiter=200, seed=3, polish=True, raise_on_failure=False
            )
            .bind(QuadraticNoDerivatives(bkd, [1.0, 1.0]), bounds, [constraint])
            .minimize(x0)
        )
        new = ScipyDifferentialEvolution(
            BackendCoordinates(bkd), maxiter=200, seed=3, polish=True
        ).minimize(
            Formulation(
                BackendObjective(QuadraticNoDerivatives(bkd, [1.0, 1.0])),
                bounds,
                (constraint,),
            ),
            Iterate(x0),
        )
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-12)
        bkd.assert_allclose(new.optima(), bkd.asarray([[0.5], [0.5]]), atol=1e-6)

    def test_search_box_for_unbounded_variables(self, bkd: Backend[Array]) -> None:
        """The formulation is unbounded; the method searches the box."""
        result = _de(bkd, maxiter=100, search_box=bkd.asarray(BOX)).minimize(
            Formulation(_objective(bkd)), Iterate(bkd.zeros((2, 1)))
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-3)

    def test_search_box_intersects_the_bounds(self, numpy_bkd: Backend[Array]) -> None:
        """Bounds [-5, 0.5] x [-5, 5] and box [-1, 5] x [-1, 5]: the box
        searched is [-1, 0.5] x [-1, 5], so the optimum is at x_0 = 0.5."""
        bkd = numpy_bkd
        bounds = bkd.asarray([[-5.0, 0.5], [-5.0, 5.0]])
        box = bkd.asarray([[-1.0, 5.0], [-1.0, 5.0]])
        result = ScipyDifferentialEvolution(
            BackendCoordinates(bkd), search_box=box, maxiter=200, seed=1
        ).minimize(Formulation(_objective(bkd), bounds), Iterate(bkd.zeros((2, 1))))
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [-0.5]]), atol=1e-6)

    def test_maxiter_is_failure_not_an_error(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = _de(bkd, maxiter=2).minimize(
            Formulation(_objective(bkd), bkd.asarray(BOX)),
            Iterate(bkd.zeros((2, 1))),
            callback=recorder,
        )
        assert not result.success() and result.nit() == 2
        assert [info.nit for info in recorder.infos] == [1, 2]
        assert all(info.value is not None for info in recorder.infos)

    def test_ignores_starting_multipliers(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        formulation = Formulation(
            _objective(bkd), bkd.asarray(BOX), (SumConstraint(bkd, 2, -10.0, 1.0),)
        )
        start = Iterate(bkd.zeros((2, 1)), (bkd.zeros((1, 1)),))
        with pytest.warns(UserWarning, match="multipliers"):
            _de(bkd, maxiter=2).minimize(formulation, start)

    def test_refuses_infinite_bounds_without_a_box(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="give search_box"):
            _de(bkd).minimize(Formulation(_objective(bkd)), Iterate(bkd.zeros((2, 1))))

    def test_refuses_an_empty_intersection(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        box = bkd.asarray([[6.0, 7.0], [-1.0, 1.0]])
        with pytest.raises(ValueError, match="does not intersect"):
            _de(bkd, search_box=box).minimize(
                Formulation(_objective(bkd), bkd.asarray(BOX)),
                Iterate(bkd.zeros((2, 1))),
            )

    def test_refuses_an_inverted_box(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        box = bkd.asarray([[1.0, -1.0], [-1.0, 1.0]])
        with pytest.raises(ValueError, match="search_box exceeds"):
            _de(bkd, search_box=box).minimize(
                Formulation(_objective(bkd)), Iterate(bkd.zeros((2, 1)))
            )

    def test_refuses_a_start_outside_the_box(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        box = bkd.asarray([[-1.0, 1.0], [-1.0, 1.0]])
        with pytest.raises(ValueError, match="outside the box searched"):
            _de(bkd, search_box=box).minimize(
                Formulation(_objective(bkd)), Iterate(bkd.asarray([[2.0], [0.0]]))
            )


class TestScipyDifferentialEvolutionStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        de = _de(bkd, search_box=bkd.asarray([[-2.0, 2.0]] * 2))
        start = Iterate(bkd.zeros((2, 1)))
        assert_stops_at(partial(de.minimize, Formulation(_objective(bkd)), start), 3)
