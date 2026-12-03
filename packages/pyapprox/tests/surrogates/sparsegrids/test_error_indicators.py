"""Tests for error indicators used in adaptive sparse grid refinement.

An indicator receives a candidate carrying its backward box and returns
an error. Cost is not applied here; the fitter turns errors into queue
order through a PriorityProtocol.

The helper builds a downward-closed selected set, registers a candidate
against it, and assembles the box from IncrementalSmolyakCoefficients,
mirroring what the fitter does. Where an indicator's value has a closed
form it is checked against that, and the box-based errors are also
checked against the surrogate difference they stand in for.

Tests run on both NumPy and PyTorch backends.
"""

import warnings
from typing import Callable, Dict, Generic, List, Tuple

import pytest

from pyapprox.multiindex import LinearGrowthRule
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.sparsegrids.basis_factory import GaussLagrangeFactory
from pyapprox.surrogates.sparsegrids.candidate_info import (
    AdaptiveGridViewProtocol,
    Candidate,
    ConfigIdx,
    SmolyakSelection,
    SubsetType,
)
from pyapprox.surrogates.sparsegrids.combination_surrogate import (
    CombinationSurrogate,
)
from pyapprox.surrogates.sparsegrids.error_indicators import (
    ErrorIndicatorProtocol,
    L2GlobalSurplusIndicator,
    L2SurplusIndicator,
    QuadratureRefinementStalled,
    QuadratureRefinementStalledError,
    SummedSubspaceVarianceIndicator,
    ZeroWeightFallback,
)
from pyapprox.surrogates.sparsegrids.quadrature_variance_indicator import (
    QuadratureVarianceIndicator,
)
from pyapprox.surrogates.sparsegrids.sample_tracker import SampleTracker
from pyapprox.surrogates.sparsegrids.smolyak import (
    IncrementalSmolyakCoefficients,
    compute_smolyak_coefficients,
)
from pyapprox.surrogates.sparsegrids.subspace import TensorProductSubspace
from pyapprox.surrogates.sparsegrids.subspace_factory import (
    TensorProductSubspaceFactory,
)
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.sparsegrids_helpers import (
    BasisFactoryConstructor,
    SharedLejaConstructor,
)
from tests._helpers.stalled_refinement import IgnoreZeroWeight


def _level_set(nvars: int, level: int) -> List[Tuple[int, ...]]:
    """Total-degree index set {k : sum(k) <= level}, in level order."""
    keys: List[Tuple[int, ...]] = []
    for total in range(level + 1):
        for key in _compositions(nvars, total):
            keys.append(key)
    return keys


def _compositions(nvars: int, total: int) -> List[Tuple[int, ...]]:
    """All non-negative integer tuples of length nvars summing to total."""
    if nvars == 1:
        return [(total,)]
    out: List[Tuple[int, ...]] = []
    for first in range(total + 1):
        for rest in _compositions(nvars - 1, total - first):
            out.append((first,) + rest)
    return out


class _Grid:
    """Minimal stand-in for the fitter's read-only view.

    Supplies get_samples, which is all L2GlobalSurplusIndicator needs,
    keyed by config as the fitter does; single fidelity is config ().
    """

    def __init__(self, samples) -> None:
        self._samples = samples

    def get_samples(self, subset: str = "all"):
        return {(): self._samples}


def _build_candidate(
    bkd,
    nvars: int,
    selected_level: int,
    candidate_index_tuple: Tuple[int, ...],
    target_fn,
    cost: float = 1.0,
):
    """Build a candidate, its grid view, and the two surrogates.

    Returns
    -------
    candidate : Candidate
        With its backward box assembled from the Smolyak coefficients.
    grid : _Grid
        Read-only view carrying every sample in the grid.
    selected : CombinationSurrogate
        Built from the selected set alone.
    sel_plus : CombinationSurrogate
        Built from the selected set plus the candidate.
    """
    marginal = UniformMarginal(-1.0, 1.0, bkd)
    factories = [GaussLagrangeFactory(marginal, bkd)] * nvars
    tp_factory = TensorProductSubspaceFactory(
        bkd, factories, LinearGrowthRule(scale=1, shift=1)
    )

    selected_keys = _level_set(nvars, selected_level)
    candidate_key = tuple(candidate_index_tuple)

    smolyak = IncrementalSmolyakCoefficients(nvars)
    for key in selected_keys:
        smolyak.add(key)

    # One subspace per key, registered so the tracker can dedupe and
    # then hand every subspace its values.
    tracker = SampleTracker(bkd, tp_factory)
    subspaces = {}
    positions = {}
    for key in selected_keys + [candidate_key]:
        idx = bkd.asarray(list(key), dtype=bkd.index_dtype())
        subspace = tp_factory(idx)
        subspaces[key] = subspace
        positions[key] = tracker.register(idx, subspace)

    all_samples = tracker.collect_unique_samples()
    tracker.append_new_values(target_fn(all_samples))
    tracker.distribute_values_to_subspaces()

    box = [(sign, subspaces[key]) for key, sign in smolyak.delta(candidate_key)]
    candidate = Candidate(
        index=bkd.asarray(list(candidate_key), dtype=bkd.index_dtype()),
        subspace=subspaces[candidate_key],
        box=box,
        new_sample_local_indices=tracker.get_unique_local_indices(
            positions[candidate_key]
        ),
        config_idx=None,
        cost=cost,
    )

    def surrogate(keys):
        indices = bkd.asarray(
            [[k[d] for k in keys] for d in range(nvars)],
            dtype=bkd.index_dtype(),
        )
        coefs = compute_smolyak_coefficients(indices, bkd)
        return CombinationSurrogate(
            bkd,
            nvars,
            [subspaces[k] for k in keys],
            coefs,
            1,
            indices=indices,
        )

    return (
        candidate,
        _Grid(all_samples),
        surrogate(selected_keys),
        surrogate(selected_keys + [candidate_key]),
    )


class TestIndicatorsSatisfyProtocol:
    """Each indicator is usable where the protocol is required."""

    @pytest.mark.parametrize(
        "indicator_cls",
        [L2SurplusIndicator, L2GlobalSurplusIndicator, SummedSubspaceVarianceIndicator],
    )
    def test_isinstance(self, bkd, indicator_cls) -> None:
        assert isinstance(indicator_cls(bkd), ErrorIndicatorProtocol)


class TestL2GlobalSurplus:
    """RMS surplus over every sample in the grid."""

    def test_zero_for_exactly_represented_function(self, bkd) -> None:
        """A linear target is exact at level 1, so adding nothing moves."""

        def target_fn(samples):
            return bkd.reshape(samples[0, :] + samples[1, :], (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert L2GlobalSurplusIndicator(bkd)(candidate, grid) < 1e-10

    @pytest.mark.slow_on("TorchBkd")
    def test_nonzero_for_underresolved_function(self, bkd) -> None:
        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert L2GlobalSurplusIndicator(bkd)(candidate, grid) > 0

    def test_matches_surrogate_difference(self, bkd) -> None:
        """The box sum stands in for I_{K+k} - I_K; check it does."""

        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, selected, sel_plus = _build_candidate(
            bkd, 2, 1, (2, 0), target_fn
        )
        samples = grid.get_samples("all")[()]
        diff = sel_plus(samples) - selected(samples)
        expected = bkd.to_float(bkd.sqrt(bkd.sum(diff * diff) / samples.shape[1]))
        got = L2GlobalSurplusIndicator(bkd)(candidate, grid)
        bkd.assert_allclose(bkd.asarray([got]), bkd.asarray([expected]), rtol=1e-10)


class TestL2Surplus:
    """RMS surplus on the candidate's new samples."""

    def test_zero_for_exactly_represented_function(self, bkd) -> None:
        def target_fn(samples):
            return bkd.reshape(samples[0, :] + samples[1, :], (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert L2SurplusIndicator(bkd)(candidate, grid) < 1e-10

    def test_nonzero_for_underresolved_function(self, bkd) -> None:
        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert L2SurplusIndicator(bkd)(candidate, grid) > 0

    def test_matches_surrogate_difference(self, bkd) -> None:
        """Checked on the new samples only, which is what it scores."""

        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, selected, sel_plus = _build_candidate(
            bkd, 2, 1, (2, 0), target_fn
        )
        local = bkd.asarray(
            list(candidate.new_sample_local_indices),
            dtype=bkd.index_dtype(),
        )
        new_samples = candidate.subspace.get_samples()[:, local]
        diff = sel_plus(new_samples) - selected(new_samples)
        expected = bkd.to_float(bkd.sqrt(bkd.sum(diff * diff) / new_samples.shape[1]))
        got = L2SurplusIndicator(bkd)(candidate, grid)
        bkd.assert_allclose(bkd.asarray([got]), bkd.asarray([expected]), rtol=1e-10)


class TestVarianceChange:
    """Change in mean and in the summed per-subspace variance."""

    def test_zero_for_constant(self, bkd) -> None:
        """A constant has no variance to expose at any level."""

        def target_fn(samples):
            return bkd.full((1, samples.shape[1]), 5.0)

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert SummedSubspaceVarianceIndicator(bkd)(candidate, grid) < 1e-6

    def test_zero_for_already_resolved_variance(self, bkd) -> None:
        def target_fn(samples):
            return bkd.reshape(samples[0, :], (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert SummedSubspaceVarianceIndicator(bkd)(candidate, grid) < 1e-6

    def test_nonzero_for_underresolved_variance(self, bkd) -> None:
        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        assert SummedSubspaceVarianceIndicator(bkd)(candidate, grid) > 0

    def test_uses_one_qoi_for_both_terms(self, bkd) -> None:
        """q* is chosen by |Delta V|, and the mean term uses that same q*.

        QoI 0 carries a large mean change and no variance change; QoI 1
        the reverse. Taking each term's max independently would sum the
        two, so the error would exceed what one QoI can produce.
        """

        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            # QoI 0: a quartic in x, shifted far from zero. QoI 1: a
            # quartic in y with no offset.
            return bkd.stack([x**4 + 100.0, y**4], axis=0)

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        indicator = SummedSubspaceVarianceIndicator(bkd)
        error = indicator(candidate, grid)

        # Recover the per-QoI changes the indicator saw.
        from pyapprox.surrogates.sparsegrids.statistics.cache import box_sum

        delta = box_sum(indicator._cache, candidate.box)
        delta_mean, delta_var = delta[0], delta[1]
        qstar = int(bkd.to_int(bkd.argmax(bkd.abs(delta_var))))
        expected = bkd.to_float(
            bkd.abs(delta_mean[qstar]) + bkd.sqrt(bkd.abs(delta_var[qstar]))
        )
        bkd.assert_allclose(bkd.asarray([error]), bkd.asarray([expected]), rtol=1e-12)

        # And it is strictly less than mixing QoIs would give, unless the
        # same QoI happens to dominate both.
        mixed = bkd.to_float(
            bkd.max(bkd.abs(delta_mean)) + bkd.max(bkd.sqrt(bkd.abs(delta_var)))
        )
        assert error <= mixed + 1e-12


class TestCacheReuse:
    """Per-subspace statistics are computed once."""

    def test_statistic_computed_once_per_subspace(self, bkd) -> None:
        """Scoring the same candidate repeatedly does not recompute."""

        def target_fn(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**4 + y**4, (1, -1))

        candidate, grid, _, _ = _build_candidate(bkd, 2, 1, (2, 0), target_fn)
        indicator = SummedSubspaceVarianceIndicator(bkd)
        for _ in range(4):
            indicator(candidate, grid)
        # The box holds 2^nnz = 2 subspaces for candidate (2, 0).
        assert indicator._cache.nentries() == len(candidate.box)


class _SelectionGrid(Generic[Array]):
    """Grid view built from data, satisfying AdaptiveGridViewProtocol."""

    def __init__(self, samples: Array, selection: SmolyakSelection[Array]) -> None:
        self._samples = samples
        self._selection = selection

    def get_samples(self, subset: SubsetType = "all") -> Dict[ConfigIdx, Array]:
        return {(): self._samples}

    def selection(self) -> SmolyakSelection[Array]:
        return self._selection


def _sum_of_squares(bkd: Backend[Array]) -> Callable[[Array], Array]:
    def target_fn(samples: Array) -> Array:
        return bkd.reshape(bkd.sum(samples**2, axis=0), (1, -1))

    return target_fn


def _stall_candidate(
    bkd: Backend[Array],
    basis: BasisFactoryConstructor[Array],
    candidate_key: Tuple[int, ...],
    target_fn: Callable[[Array], Array],
) -> Tuple[Candidate[Array], _SelectionGrid[Array]]:
    """Build a 2D candidate on U[0,1] grown one point per level.

    The selected set is {k : sum(k) <= 1}. With a Leja ``basis`` (both
    dimensions sharing one sequence through ``SharedLejaConstructor``)
    the level-1 rule in each dimension is {0.5, 1} with weights [1, 0], so
    candidate (1, 1) adds only weightless points.
    """
    nvars = 2
    marginal = UniformMarginal(0.0, 1.0, bkd)
    factories = [basis(marginal, bkd) for _ in range(nvars)]
    tp_factory = TensorProductSubspaceFactory(
        bkd, factories, LinearGrowthRule(scale=1, shift=1)
    )
    selected_keys = _level_set(nvars, 1)
    smolyak = IncrementalSmolyakCoefficients(nvars)
    for key in selected_keys:
        smolyak.add(key)

    tracker = SampleTracker(bkd, tp_factory)
    subspaces: Dict[Tuple[int, ...], TensorProductSubspace[Array]] = {}
    positions: Dict[Tuple[int, ...], int] = {}
    for key in selected_keys + [candidate_key]:
        idx = bkd.asarray(list(key), dtype=bkd.index_dtype())
        subspace = tp_factory(idx)
        subspaces[key] = subspace
        positions[key] = tracker.register(idx, subspace)

    all_samples = tracker.collect_unique_samples()
    tracker.append_new_values(target_fn(all_samples))
    tracker.distribute_values_to_subspaces()
    candidate = Candidate(
        index=bkd.asarray(list(candidate_key), dtype=bkd.index_dtype()),
        subspace=subspaces[candidate_key],
        box=[(sign, subspaces[key]) for key, sign in smolyak.delta(candidate_key)],
        new_sample_local_indices=tracker.get_unique_local_indices(
            positions[candidate_key]
        ),
        config_idx=None,
        cost=1.0,
    )
    selection = SmolyakSelection(
        terms=tuple((coef, subspaces[key]) for key, coef in smolyak.nonzero_items())
    )
    return candidate, _SelectionGrid(all_samples, selection)


def _summed(bkd: Backend[Array]) -> ErrorIndicatorProtocol[Array]:
    return SummedSubspaceVarianceIndicator(bkd)


def _quadrature(bkd: Backend[Array]) -> ErrorIndicatorProtocol[Array]:
    return QuadratureVarianceIndicator(bkd)


_QUADRATURE_SCORED = pytest.mark.parametrize(
    "make_indicator", [_summed, _quadrature], ids=["summed", "quadrature"]
)


class TestStalledRefinementDetection:
    """Zero error caused by weightless new points raises.

    A nested rule can place a new point where it takes essentially none
    of the quadrature weight. Every moment the rule computes is then
    unchanged, the signed box sum is exactly zero, and the candidate is
    scored as fully resolved, so its dimension is never refined again.
    Zero error has innocent causes too, so the weights decide, not the
    error alone.
    """

    @_QUADRATURE_SCORED
    def test_raises_when_new_points_carry_no_weight(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        with pytest.raises(QuadratureRefinementStalledError, match="zero error"):
            make_indicator(bkd)(candidate, grid)

    @_QUADRATURE_SCORED
    def test_raises_every_time_not_once(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """No reported-once state: a handler sees every stalled candidate."""
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        indicator = make_indicator(bkd)
        for _ in range(3):
            with pytest.raises(QuadratureRefinementStalledError):
                indicator(candidate, grid)

    def test_error_carries_candidate_and_weight(self, bkd: Backend[Array]) -> None:
        """A handler can identify the candidate and how little it weighs."""
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        with pytest.raises(QuadratureRefinementStalledError) as info:
            SummedSubspaceVarianceIndicator(bkd)(candidate, grid)
        assert info.value.candidate() is candidate
        assert info.value.weight_fraction() < 1e-12

    def test_message_says_how_to_continue(self, bkd: Backend[Array]) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        with pytest.raises(QuadratureRefinementStalledError) as info:
            QuadratureVarianceIndicator(bkd)(candidate, grid)
        message = str(info.value)
        assert "QuadratureVarianceIndicator" in message
        assert "(1, 1)" in message
        for advice in (
            "LinearGrowthRule(scale=2, shift=1)",
            "L2SurplusIndicator",
            "PCEVarianceIndicator",
            "ZeroWeightFallback",
            "set_error_indicator",
            "rescore",
        ):
            assert advice in message

    @_QUADRATURE_SCORED
    def test_zero_score_with_weighted_points_is_silent(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """A target that ignores the refined dimension is not a stall.

        The candidate refines x on a Gauss rule, whose points all carry
        weight, and the target is identically zero there, so the score
        is exactly 0.0 and the weight check must keep it from raising.
        """

        def zero(samples: Array) -> Array:
            return bkd.zeros((1, samples.shape[1]))

        candidate, grid = _stall_candidate(bkd, GaussLagrangeFactory, (2, 0), zero)
        assert make_indicator(bkd)(candidate, grid) == 0.0

    @_QUADRATURE_SCORED
    def test_target_ignoring_dimension_is_silent(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """Refining x for a y-only target scores near zero and does not raise."""

        def y_only(samples: Array) -> Array:
            return bkd.reshape(samples[1] ** 3, (1, -1))

        candidate, grid = _stall_candidate(bkd, GaussLagrangeFactory, (2, 0), y_only)
        assert make_indicator(bkd)(candidate, grid) < 1e-6

    @_QUADRATURE_SCORED
    def test_gauss_new_points_are_silent(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """A Gauss rule gives every point weight; the same candidate scores."""
        candidate, grid = _stall_candidate(
            bkd, GaussLagrangeFactory, (1, 1), _sum_of_squares(bkd)
        )
        make_indicator(bkd)(candidate, grid)

    @_QUADRATURE_SCORED
    def test_nonzero_score_is_silent(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """The level-2 Leja candidate scores, so there is no stall to report."""
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (2, 0), _sum_of_squares(bkd)
        )
        assert make_indicator(bkd)(candidate, grid) > 0.0


class _FixedScore(Generic[Array]):
    """Indicator returning a fixed score and recording what it scored."""

    def __init__(self, score: float) -> None:
        self._score = score
        self._calls: List[Candidate[Array]] = []

    def __call__(
        self, candidate: Candidate[Array], grid: AdaptiveGridViewProtocol[Array]
    ) -> float:
        self._calls.append(candidate)
        return self._score

    def calls(self) -> List[Candidate[Array]]:
        return self._calls


class _RaisesValueError(Generic[Array]):
    """Indicator failing for a reason other than a stall."""

    def __call__(
        self, candidate: Candidate[Array], grid: AdaptiveGridViewProtocol[Array]
    ) -> float:
        raise ValueError("unrelated failure")


class TestZeroWeightFallback:
    """Stalled candidates are scored by the fallback, the rest by inner."""

    @_QUADRATURE_SCORED
    def test_stalled_candidate_gets_fallback_score(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        fallback: _FixedScore[Array] = _FixedScore(0.125)
        wrapper = ZeroWeightFallback(make_indicator(bkd), fallback)
        with pytest.warns(QuadratureRefinementStalled, match="_FixedScore"):
            assert wrapper(candidate, grid) == 0.125
        assert fallback.calls() == [candidate]

    @_QUADRATURE_SCORED
    def test_other_candidates_get_inner_score(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        """The fallback is not consulted unless inner stalls."""
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (2, 0), _sum_of_squares(bkd)
        )
        fallback: _FixedScore[Array] = _FixedScore(0.125)
        wrapper = ZeroWeightFallback(make_indicator(bkd), fallback)
        expected = make_indicator(bkd)(candidate, grid)
        with warnings.catch_warnings():
            warnings.simplefilter("error", QuadratureRefinementStalled)
            assert wrapper(candidate, grid) == expected
        assert fallback.calls() == []

    def test_l2_surplus_fallback(self, bkd: Backend[Array]) -> None:
        """The recommended fallback scores the stalled candidate nonzero.

        The target needs an x-y interaction: candidate (1, 1) adds only
        mixed terms, so an additive target leaves it no surplus.
        """

        def product(samples: Array) -> Array:
            return bkd.reshape(samples[0] * samples[1], (1, -1))

        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), product
        )
        wrapper = ZeroWeightFallback(
            SummedSubspaceVarianceIndicator(bkd), L2SurplusIndicator(bkd)
        )
        with pytest.warns(QuadratureRefinementStalled):
            error = wrapper(candidate, grid)
        bkd.assert_allclose(
            bkd.asarray([error]),
            bkd.asarray([L2SurplusIndicator(bkd)(candidate, grid)]),
            rtol=1e-12,
        )
        assert error > 0.0

    def test_warns_once_per_wrapper(self, bkd: Backend[Array]) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        first = ZeroWeightFallback(
            SummedSubspaceVarianceIndicator(bkd), _FixedScore(0.125)
        )
        second = ZeroWeightFallback(
            SummedSubspaceVarianceIndicator(bkd), _FixedScore(0.125)
        )
        with pytest.warns(QuadratureRefinementStalled) as record:
            for _ in range(3):
                first(candidate, grid)
                second(candidate, grid)
        assert len(record) == 2

    def test_fallback_that_stalls_propagates(self, bkd: Backend[Array]) -> None:
        """A quadrature-scored fallback cannot rescue the candidate."""
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        wrapper = ZeroWeightFallback(
            SummedSubspaceVarianceIndicator(bkd), QuadratureVarianceIndicator(bkd)
        )
        with pytest.warns(QuadratureRefinementStalled):
            with pytest.raises(QuadratureRefinementStalledError):
                wrapper(candidate, grid)

    def test_other_errors_propagate(self, bkd: Backend[Array]) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (2, 0), _sum_of_squares(bkd)
        )
        inner: _RaisesValueError[Array] = _RaisesValueError()
        wrapper = ZeroWeightFallback(inner, _FixedScore(0.125))
        with pytest.raises(ValueError, match="unrelated"):
            wrapper(candidate, grid)

    def test_satisfies_protocol(self, bkd: Backend[Array]) -> None:
        wrapper = ZeroWeightFallback(
            SummedSubspaceVarianceIndicator(bkd), L2SurplusIndicator(bkd)
        )
        assert isinstance(wrapper, ErrorIndicatorProtocol)

    def test_rejects_non_indicators(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="inner"):
            ZeroWeightFallback(3.0, L2SurplusIndicator(bkd))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="fallback"):
            ZeroWeightFallback(
                SummedSubspaceVarianceIndicator(bkd),
                3.0,  # type: ignore[arg-type]
            )


class TestIgnoreZeroWeight:
    """The test helper reproducing a stall: weightless candidates score zero."""

    @_QUADRATURE_SCORED
    def test_stalled_candidate_scores_zero(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        wrapper = IgnoreZeroWeight(make_indicator(bkd))
        with pytest.warns(QuadratureRefinementStalled, match="zero"):
            assert wrapper(candidate, grid) == 0.0

    @_QUADRATURE_SCORED
    def test_other_candidates_get_inner_score(
        self,
        bkd: Backend[Array],
        make_indicator: Callable[[Backend[Array]], ErrorIndicatorProtocol[Array]],
    ) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (2, 0), _sum_of_squares(bkd)
        )
        wrapper = IgnoreZeroWeight(make_indicator(bkd))
        with warnings.catch_warnings():
            warnings.simplefilter("error", QuadratureRefinementStalled)
            assert wrapper(candidate, grid) == make_indicator(bkd)(candidate, grid)

    def test_warns_once(self, bkd: Backend[Array]) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (1, 1), _sum_of_squares(bkd)
        )
        wrapper = IgnoreZeroWeight(SummedSubspaceVarianceIndicator(bkd))
        with pytest.warns(QuadratureRefinementStalled) as record:
            for _ in range(3):
                wrapper(candidate, grid)
        assert len(record) == 1

    def test_other_errors_propagate(self, bkd: Backend[Array]) -> None:
        candidate, grid = _stall_candidate(
            bkd, SharedLejaConstructor(), (2, 0), _sum_of_squares(bkd)
        )
        with pytest.raises(ValueError, match="unrelated"):
            inner: _RaisesValueError[Array] = _RaisesValueError()
            IgnoreZeroWeight(inner)(candidate, grid)

    def test_satisfies_protocol(self, bkd: Backend[Array]) -> None:
        wrapper = IgnoreZeroWeight(SummedSubspaceVarianceIndicator(bkd))
        assert isinstance(wrapper, ErrorIndicatorProtocol)

    def test_rejects_non_indicator(self) -> None:
        with pytest.raises(TypeError, match="inner"):
            IgnoreZeroWeight(3.0)  # type: ignore[arg-type]
