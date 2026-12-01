"""BayesianOptimizer's injected refit fitter: used on the steps the
schedule does not re-optimize, seeded after each full fit, and checked at
construction."""

from typing import Generic, List, Tuple

import pytest

from pyapprox.bayesopt.acquisition.analytic import ExpectedImprovement
from pyapprox.bayesopt.acquisition_optimizer import AcquisitionOptimizer
from pyapprox.bayesopt.domain.box import BoxDomain
from pyapprox.bayesopt.fitter_adapter import (
    GPFitterAdapter,
    GPFixedFitterAdapter,
    GPIncrementalFitterAdapter,
)
from pyapprox.bayesopt.hp_schedule import EveryKSchedule
from pyapprox.bayesopt.optimizer import BayesianOptimizer
from pyapprox.bayesopt.protocols import (
    RefitFitterProtocol,
    SurrogateFitterProtocol,
    SurrogateProtocol,
)
from pyapprox.kernels.matern import Matern52Kernel
from pyapprox.optimization.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.scipy.scipy_slsqp import ScipySLSQP
from pyapprox.surrogates.gaussianprocess.exact import ExactGaussianProcess
from pyapprox.surrogates.gaussianprocess.fitters.maximum_likelihood_fitter import (
    GPMaximumLikelihoodFitter,
)
from pyapprox.util.backends.protocols import Array, Backend


class _RecordingRefitFitter(Generic[Array]):
    """Refits with fixed hyperparameters and records the calls, in order."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._inner = GPIncrementalFitterAdapter(bkd)
        self.calls: List[Tuple[str, int]] = []
        self.seeds: List[SurrogateProtocol[Array]] = []

    def fit(
        self, surrogate: SurrogateProtocol[Array], X: Array, y: Array
    ) -> SurrogateProtocol[Array]:
        self.calls.append(("fit", X.shape[1]))
        return self._inner.fit(surrogate, X, y)

    def set_prev_surrogate(self, surrogate: SurrogateProtocol[Array]) -> None:
        self.calls.append(("seed", 0))
        self.seeds.append(surrogate)
        self._inner.set_prev_surrogate(surrogate)


def _optimizer(
    bkd: Backend[Array],
    refit_fitter: RefitFitterProtocol[Array],
    fitter: SurrogateFitterProtocol[Array],
) -> BayesianOptimizer[Array]:
    kernel = Matern52Kernel(bkd.asarray([1.0]), (0.1, 10.0), 1, bkd)
    return BayesianOptimizer(
        domain=BoxDomain(bkd.asarray([[0.0, 1.0]]), bkd),
        fitter=fitter,
        refit_fitter=refit_fitter,
        acquisition=ExpectedImprovement(),
        acquisition_optimizer=AcquisitionOptimizer(
            ScipySLSQP(BackendCoordinates(bkd), maxiter=100),
            bkd,
            n_restarts=2,
            n_raw_candidates=20,
        ),
        bkd=bkd,
        surrogate_template=ExactGaussianProcess(kernel, 1, bkd, nugget=1e-6),
        hp_schedule=EveryKSchedule(3),
    )


class TestRefitFitter:
    def test_used_between_full_fits_and_seeded_by_them(
        self, bkd: Backend[Array]
    ) -> None:
        """Four tells of one point under EveryKSchedule(3): tells 0 and 3
        re-optimize and seed the refit fitter with their surrogate; tells
        1 and 2 go through the refit fitter."""
        refit: _RecordingRefitFitter[Array] = _RecordingRefitFitter(bkd)
        bo = _optimizer(bkd, refit, GPFitterAdapter(GPMaximumLikelihoodFitter(bkd)))
        surrogates = []
        for x in (0.1, 0.4, 0.7, 0.9):
            bo.tell(bkd.asarray([[x]]), bkd.asarray([[(x - 0.5) ** 2]]))
            surrogates.append(bo.surrogate())
        assert refit.calls == [("seed", 0), ("fit", 2), ("fit", 3), ("seed", 0)]
        assert refit.seeds[0] is surrogates[0] and refit.seeds[1] is surrogates[3]

    def test_fixed_adapter_satisfies_the_protocol(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        assert isinstance(GPFixedFitterAdapter(numpy_bkd), RefitFitterProtocol)
        assert isinstance(GPIncrementalFitterAdapter(numpy_bkd), RefitFitterProtocol)

    def test_refuses_a_refit_fitter_without_seeding(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        full = GPFitterAdapter(GPMaximumLikelihoodFitter(bkd))
        with pytest.raises(TypeError, match="RefitFitterProtocol"):
            _optimizer(bkd, full, full)  # type: ignore[arg-type]

    def test_refuses_a_non_fitter(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(TypeError, match="SurrogateFitterProtocol"):
            _optimizer(
                bkd,
                GPIncrementalFitterAdapter(bkd),
                object(),  # type: ignore[arg-type]
            )
