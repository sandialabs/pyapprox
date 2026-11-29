"""Tests of BackendAdam over formulations."""

from functools import partial
from typing import Callable, Generic

import pytest

from pyapprox.functions.autograd import autograd_derivatives
from pyapprox.functions.derivatives import Derivatives
from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.adam.adam_optimizer import AdamOptimizer
from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter.hyperparameter import HyperParameter
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    CountingObjective,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    Rosenbrock,
    SumConstraint,
    assert_stops_at,
)

BOX = [[-5.0, 5.0], [-5.0, 5.0]]
CENTER = [1.0, -0.5]


def _quadratic(bkd: Backend[Array]) -> BackendObjective[Array]:
    return BackendObjective(QuadraticWithJacobian(bkd, CENTER))


def _start(bkd: Backend[Array]) -> Iterate[Array]:
    return Iterate(bkd.zeros((2, 1)))


class TestBackendAdam:
    def test_iterates_match_todays_optimizer(self, bkd: Backend[Array]) -> None:
        """While the value decreases at every step, today's optimizer
        returns its last iterate, so a run of k steps gives the iterate
        reported at iteration k."""
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        nsteps = 5
        BackendAdam(bkd, lr=0.01, maxiter=nsteps).minimize(
            Formulation(_quadratic(bkd), bkd.asarray(BOX)),
            _start(bkd),
            callback=recorder,
        )
        assert [info.nit for info in recorder.infos] == list(range(1, nsteps + 1))
        values = [info.value for info in recorder.infos]
        assert all(
            b is not None and a is not None and b < a
            for a, b in zip(values, values[1:])
        )
        for k, iterate in enumerate(recorder.iterates(), start=1):
            old: AdamOptimizer[Array] = AdamOptimizer(lr=0.01, maxiter=k)
            old.bind(QuadraticWithJacobian(bkd, CENTER), bkd.asarray(BOX))
            bkd.assert_allclose(
                iterate, old.minimize(bkd.zeros((2, 1))).optima(), rtol=1e-15
            )

    def test_converges_on_a_quadratic(self, bkd: Backend[Array]) -> None:
        result = BackendAdam(bkd, lr=0.1, maxiter=1000).minimize(
            Formulation(_quadratic(bkd), bkd.asarray(BOX)), _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(CENTER)[:, None], atol=1e-3)
        assert result.success() and result.nit() == 1000
        assert "no convergence test" in result.message()

    def test_result_pairs_the_iterate_with_its_value(self, bkd: Backend[Array]) -> None:
        """A large step makes Adam overshoot, so the best value is not the
        last one; the result's value is the objective at its iterate."""
        objective = Rosenbrock(bkd, 2)
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendAdam(bkd, lr=0.5, maxiter=30).minimize(
            Formulation(BackendObjective(objective)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
            callback=recorder,
        )
        last = recorder.infos[-1].value
        assert last is not None and result.fun() < last
        bkd.assert_allclose(
            bkd.asarray([result.fun()]),
            objective(result.optima())[0],
            rtol=1e-12,
        )

    def test_gtol_stops_successfully(self, bkd: Backend[Array]) -> None:
        gtol = 1e-4
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        quadratic = QuadraticWithJacobian(bkd, CENTER)
        result = BackendAdam(bkd, lr=0.1, maxiter=5000, gtol=gtol).minimize(
            Formulation(BackendObjective(quadratic)), _start(bkd), callback=recorder
        )
        assert result.success() and 0 < result.nit() < 5000
        assert "gtol" in result.message()
        assert len(recorder.infos) == result.nit()
        last = recorder.iterates()[-1]
        assert bkd.to_float(bkd.norm(quadratic.jacobian(last))) <= gtol

    def test_gtol_not_reached_is_failure(self, bkd: Backend[Array]) -> None:
        result = BackendAdam(bkd, lr=0.01, maxiter=3, gtol=1e-12).minimize(
            Formulation(_quadratic(bkd)), _start(bkd)
        )
        assert not result.success() and result.nit() == 3
        assert "maxiter" in result.message()

    def test_bounds_clip_the_iterates(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray([[-5.0, 0.5], [0.0, 5.0]])
        result = BackendAdam(bkd, lr=0.1, maxiter=1000).minimize(
            Formulation(_quadratic(bkd), bounds), _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [0.0]]), atol=1e-12)

    def test_one_gradient_point_per_step(self, bkd: Backend[Array]) -> None:
        """Each step opens one point for value and gradient; the last
        iterate is opened once for its value."""
        objective = CountingObjective(_quadratic(bkd))
        BackendAdam(bkd, maxiter=4).minimize(Formulation(objective), _start(bkd))
        assert objective.opened == [Needs(gradient=True)] * 4 + [Needs()]

    def test_refuses_an_objective_without_gradient(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        objective = BackendObjective(QuadraticNoDerivatives(bkd, CENTER))
        with pytest.raises(ValueError, match="gradient"):
            BackendAdam(bkd).minimize(Formulation(objective), _start(bkd))

    def test_refuses_constraints(self, numpy_bkd: Backend[Array]) -> None:
        """An untyped caller's constraints are refused at run time (mypy
        refuses them from typed callers)."""
        bkd = numpy_bkd
        formulation = Formulation(
            _quadratic(bkd), constraints=(SumConstraint(bkd, 2, 1.0, 1.0),)
        )
        with pytest.raises(ValueError, match="box bounds only"):
            BackendAdam(bkd).minimize(formulation, _start(bkd))  # type: ignore[arg-type]

    def test_refuses_inverted_bounds(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        bounds = bkd.asarray([[1.0, -1.0], [-1.0, 1.0]])
        with pytest.raises(ValueError, match="lower bound exceeds"):
            BackendAdam(bkd).minimize(Formulation(_quadratic(bkd), bounds), _start(bkd))

    @pytest.mark.parametrize(
        "build, match",
        [
            (lambda b: BackendAdam(b, lr=0.0), "lr"),
            (lambda b: BackendAdam(b, eps=-1.0), "eps"),
            (lambda b: BackendAdam(b, beta1=1.0), "beta1"),
            (lambda b: BackendAdam(b, beta2=-0.1), "beta2"),
            (lambda b: BackendAdam(b, maxiter=0), "maxiter"),
            (lambda b: BackendAdam(b, gtol=0.0), "gtol"),
        ],
    )
    def test_refuses_bad_options(
        self,
        numpy_bkd: Backend[Array],
        build: Callable[[Backend[Array]], BackendAdam[Array]],
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            build(numpy_bkd)


class _InPlaceLeaf(HyperParameter[Array]):
    """Control: the setter as it was, writing into the stored values."""

    def set_active_values(self, active_values: Array) -> None:
        values = self._values
        values[self._active_indices] = active_values  # type: ignore[index]


class _LeafLoss(Generic[Array]):
    """sum((values - target)**2) through set_active_values of a leaf whose
    middle entry is fixed, differentiated by autograd, as the ELBO and the
    deep GP losses are."""

    def __init__(
        self, bkd: AutodiffBackend[Array], leaf: HyperParameter[Array]
    ) -> None:
        self._bkd = bkd
        self._leaf = leaf
        leaf.set_active_indices(bkd.asarray([0, 2], dtype=bkd.index_dtype()))
        self._target = bkd.asarray([0.5, 2.0, -1.5])
        self._derivs = autograd_derivatives(self, bkd)

    def bkd(self) -> AutodiffBackend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 1

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def __call__(self, samples: Array) -> Array:
        bkd = self._bkd
        self._leaf.set_active_values(samples[:, 0])
        residual = self._leaf.get_values() - self._target
        return bkd.reshape(bkd.sum(residual * residual), (1, 1))


def _fit_leaf(
    bkd: AutodiffBackend[Array], leaf: HyperParameter[Array]
) -> OptimizerResult[Array, Array]:
    return BackendAdam(bkd, lr=1e-1, maxiter=200).minimize(
        Formulation(BackendObjective(_LeafLoss(bkd, leaf))),
        Iterate(bkd.asarray([[1.0], [3.0]])),
    )


def _leaf(bkd: Backend[Array], cls: type = HyperParameter) -> HyperParameter[Array]:
    leaf: HyperParameter[Array] = cls(
        "theta", 3, bkd.asarray([1.0, 2.0, 3.0]), (-10.0, 10.0), bkd
    )
    return leaf


class TestBackendAdamOnSetterLosses:
    def test_fitted_leaf_holds_no_graph(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """A partly active leaf fitted through its setter by autograd
        gradients ends untracked, at the optimum, with its fixed entry
        kept: the fitted object holds no stale graph."""
        bkd = autodiff_bkd
        leaf = _leaf(bkd)
        result = _fit_leaf(bkd, leaf)
        assert not bkd.tracks_gradient(leaf.get_values())
        bkd.assert_allclose(result.optima(), bkd.asarray([[0.5], [-1.5]]), atol=1e-3)
        bkd.assert_allclose(leaf.get_values()[1:2], bkd.asarray([2.0]))

    def test_control_in_place_leaf_keeps_a_graph(
        self, torch_bkd: AutodiffBackend[Array]
    ) -> None:
        """The check catches the defect: with the in-place setter the
        fitted leaf stays tracked. Torch only: the in-place write fails
        outright on immutable arrays."""
        bkd = torch_bkd
        leaf = _leaf(bkd, _InPlaceLeaf)
        _fit_leaf(bkd, leaf)
        assert bkd.tracks_gradient(leaf.get_values())


class TestBackendAdamStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        adam = BackendAdam(bkd, lr=1e-2, maxiter=50)
        infos = assert_stops_at(
            partial(adam.minimize, Formulation(_quadratic(bkd)), _start(bkd)), 5
        )
        assert infos[-1].x is not None
