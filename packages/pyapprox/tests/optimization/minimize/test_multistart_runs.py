"""Tests of MultiStart and UniformStarts over formulations."""

from typing import Generic, List, Never, Optional

import numpy as np
import pytest

from pyapprox.functions.derivatives import Derivatives
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
)
from pyapprox.optimization.minimize.multistart import MultiStartOptimizer
from pyapprox.optimization.minimize.multistart_runs import MultiStart, UniformStarts
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.lbfgsb import LBFGSBOptimizer
from pyapprox.optimization.minimize.scipy.scipy_lbfgsb import ScipyLBFGSB
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import CallbackRecorder, Rosenbrock

BOX = [[-3.0, 3.0], [-1.0, 2.0]]


class _Wavy(Generic[Array]):
    """f(x) = sum_i cos(3 x_i) + 0.1 x_i^2: several local minima in BOX."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._derivs = Derivatives.first_order(jacobian=self.jacobian)

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        bkd = self._bkd
        terms = bkd.cos(3.0 * samples) + 0.1 * samples * samples
        return bkd.sum(terms, axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        return (-3.0 * self._bkd.sin(3.0 * sample) + 0.2 * sample).T


class _Stage(Generic[Array]):
    """Records each start; ends there, valued at the sum of its entries,
    after ``nit`` reported iterations."""

    def __init__(self, bkd: Backend[Array], nit: int) -> None:
        self._bkd, self._nit = bkd, nit
        self.starts: List[Iterate[Array]] = []

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        self.starts.append(start)
        value = self._bkd.to_float(self._bkd.sum(start.x))
        for nit in range(1, self._nit + 1):
            if callback is not None:
                callback(IterationInfo(start.x, nit, value))
        return OptimizerResult(start.x, value, value < 0.0, f"{value}", self._nit)


def _formulation(bkd: Backend[Array]) -> Formulation[Array, Array]:
    return Formulation(BackendObjective(_Wavy(bkd)), bkd.asarray(BOX))


class TestMultiStart:
    def test_starts_are_todays_draws(self, bkd: Backend[Array]) -> None:
        """The first run starts from the caller's start, the others from
        the uniform draws today's MultiStartOptimizer makes."""
        stage = _Stage(bkd, 1)
        x0 = bkd.asarray([[0.5], [0.5]])
        MultiStart(stage, 4, sampler=UniformStarts(bkd), seed=7).minimize(
            _formulation(bkd), Iterate(x0)
        )
        rng = np.random.default_rng(7)
        lower, upper = np.asarray(BOX)[:, 0], np.asarray(BOX)[:, 1]
        expected = [x0] + [
            bkd.asarray(rng.uniform(lower, upper))[:, None] for _ in range(3)
        ]
        assert len(stage.starts) == 4
        for start, x in zip(stage.starts, expected):
            bkd.assert_allclose(start.x, x, rtol=1e-15)
            assert start.multipliers is None

    def test_matches_todays_multistart(self, bkd: Backend[Array]) -> None:
        """From (-2.9, 0.5) a single run stops at the bound x_0 = -3, a
        local minimum; the drawn starts reach a lower one, as today's."""
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[-2.9], [0.5]])
        old_multistart: MultiStartOptimizer[Array] = MultiStartOptimizer(
            LBFGSBOptimizer[Array](), 5, seed=3
        )
        old = old_multistart.bind(_Wavy(bkd), bounds).minimize(x0)
        new = MultiStart(
            ScipyLBFGSB(BackendCoordinates(bkd)), 5, sampler=UniformStarts(bkd), seed=3
        ).minimize(_formulation(bkd), Iterate(x0))
        single = ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
            _formulation(bkd), Iterate(x0)
        )
        assert new.success() and new.fun() < single.fun() - 0.1
        bkd.assert_allclose(new.optima(), old.optima(), atol=1e-8)
        bkd.assert_allclose(
            bkd.asarray([new.fun()]), bkd.asarray([old.fun()]), rtol=1e-12
        )

    def test_keeps_the_smallest_value(self, numpy_bkd: Backend[Array]) -> None:
        """The best run's result, with every run's iterations; the
        callback numbers each run's reports after the earlier runs'."""
        bkd = numpy_bkd
        stage = _Stage(bkd, 2)
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = MultiStart(stage, 4, sampler=UniformStarts(bkd), seed=0).minimize(
            _formulation(bkd), Iterate(bkd.asarray([[1.0], [1.0]])), callback=recorder
        )
        values = [bkd.to_float(bkd.sum(start.x)) for start in stage.starts]
        best = int(np.argmin(values))
        bkd.assert_allclose(result.optima(), stage.starts[best].x)
        assert result.fun() == min(values) and result.nit() == 8
        assert result.success() == (min(values) < 0.0)
        assert [info.nit for info in recorder.infos] == list(range(1, 9))

    def test_repeated_runs_draw_the_same_starts(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        stage = _Stage(bkd, 1)
        multistart = MultiStart(stage, 3, sampler=UniformStarts(bkd), seed=11)
        for _ in range(2):
            multistart.minimize(_formulation(bkd), Iterate(bkd.zeros((2, 1))))
        for first, second in zip(stage.starts[:3], stage.starts[3:]):
            bkd.assert_allclose(first.x, second.x, rtol=0.0, atol=0.0)

    def test_one_start_is_the_caller_start(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        stage = _Stage(bkd, 1)
        unbounded = Formulation(BackendObjective(Rosenbrock(bkd, 2)))
        result = MultiStart(stage, 1, sampler=UniformStarts(bkd)).minimize(
            unbounded, Iterate(bkd.asarray([[-1.0], [2.0]]))
        )
        assert len(stage.starts) == 1 and result.fun() == 1.0

    def test_refuses_bad_arguments(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        sampler: UniformStarts[Array] = UniformStarts(bkd)
        with pytest.raises(ValueError, match="nstarts"):
            MultiStart(_Stage(bkd, 1), 0, sampler=sampler)
        with pytest.raises(TypeError, match="optimizer must satisfy"):
            MultiStart("not a stage", 2, sampler=sampler)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="sampler must satisfy"):
            MultiStart(_Stage(bkd, 1), 2, sampler="no")  # type: ignore[arg-type]


class TestUniformStarts:
    def test_draws_inside_the_bounds(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(5)
        draws = [UniformStarts(bkd)(_formulation(bkd), rng) for _ in range(50)]
        stacked = bkd.hstack(draws)
        bounds = bkd.asarray(BOX)
        assert tuple(draws[0].shape) == (2, 1)
        assert bkd.to_bool(bkd.all(stacked >= bounds[:, 0:1]))
        assert bkd.to_bool(bkd.all(stacked < bounds[:, 1:2]))
        assert draws[0].dtype == bounds.dtype

    @pytest.mark.parametrize("bounds", [None, [[0.0, 1.0], [0.0, float("inf")]]])
    def test_refuses_infinite_or_missing_bounds(
        self, numpy_bkd: Backend[Array], bounds: Optional[List[List[float]]]
    ) -> None:
        bkd = numpy_bkd
        formulation: Formulation[Array, Array, Never] = Formulation(
            BackendObjective(Rosenbrock(bkd, 2)),
            None if bounds is None else bkd.asarray(bounds),
        )
        with pytest.raises(ValueError, match="finite bounds"):
            UniformStarts(bkd)(formulation, np.random.default_rng(0))
