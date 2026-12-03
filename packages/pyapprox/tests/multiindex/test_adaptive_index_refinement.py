"""Tests for AdaptiveIndexRefinement.

The refinement returns the highest-priority candidate multi-index itself as
its sample (a placeholder for subspace quadrature points). These tests pin
that contract: the sample's shape and dtype, the error and refinement
bookkeeping, and the guards on the step order.
"""

from typing import Callable

import pytest

from pyapprox.multiindex.adaptive import AdaptiveIndexRefinement
from pyapprox.multiindex.admissibility import MaxLevelCriteria
from pyapprox.multiindex.basis_generator import BasisIndexGenerator
from pyapprox.multiindex.generators import IterativeIndexGenerator
from pyapprox.multiindex.utils import (
    compute_hyperbolic_indices,
    sort_indices_lexiographically,
)
from pyapprox.util.backends.precision import Precision
from pyapprox.util.backends.protocols import Array, Backend


def _refinement(
    bkd: Backend[Array], max_level: int = 2
) -> AdaptiveIndexRefinement[Array]:
    """Refinement over the total-degree set of level ``max_level`` in 2D,
    started from the zero index."""
    index_gen = IterativeIndexGenerator[Array](nvars=2, bkd=bkd)
    index_gen.set_admissibility_criteria(MaxLevelCriteria(max_level, 1.0, bkd))
    index_gen.set_selected_indices(bkd.zeros((2, 1), dtype=bkd.index_dtype()))
    basis_gen = BasisIndexGenerator[Array](bkd, nvars=2)
    return AdaptiveIndexRefinement(bkd, index_gen, basis_gen)


def _level_sum(bkd: Backend[Array]) -> Callable[[Array], Array]:
    def func(samples: Array) -> Array:
        return bkd.sum(samples, axis=0, keepdims=True)

    return func


class TestAdaptiveIndexRefinement:
    def test_step_samples_is_candidate_index_in_real_dtype(
        self, bkd: Backend[Array]
    ) -> None:
        adaptive = _refinement(bkd)
        adaptive.initialize()
        samples = adaptive.step_samples()
        assert samples is not None
        assert samples.shape == (2, 1)
        assert samples.dtype == bkd.real_dtype()
        # The two initial candidates are the unit indices.
        bkd.assert_allclose(bkd.sum(samples, axis=0), bkd.asarray([1.0]))
        bkd.assert_allclose(bkd.max(samples, axis=0), bkd.asarray([1.0]))

    def test_step_samples_follows_configured_precision(
        self, bkd: Backend[Array]
    ) -> None:
        single = bkd.replace(precision=Precision.SINGLE)
        adaptive = _refinement(single)
        adaptive.initialize()
        samples = adaptive.step_samples()
        assert samples is not None
        assert samples.dtype == single.real_dtype()

    def test_step_samples_none_before_initialize(self, bkd: Backend[Array]) -> None:
        adaptive = _refinement(bkd)
        assert adaptive.step_samples() is None

    def test_step_values_before_step_samples_raises(self, bkd: Backend[Array]) -> None:
        adaptive = _refinement(bkd)
        adaptive.initialize()
        with pytest.raises(RuntimeError, match="step_samples"):
            adaptive.step_values(bkd.zeros((1, 1)))

    def test_refine_to_tolerance_selects_total_degree_set(
        self, bkd: Backend[Array]
    ) -> None:
        adaptive = _refinement(bkd, max_level=2)
        adaptive.initialize()
        assert adaptive.nselected() == 1
        assert adaptive.ncandidates() == 2

        # Tolerance zero: refine until no candidate is left.
        adaptive.refine_to_tolerance(_level_sum(bkd), tolerance=0.0)

        expected = compute_hyperbolic_indices(2, 2, 1.0, bkd)
        selected = sort_indices_lexiographically(adaptive.get_selected_indices(), bkd)
        bkd.assert_allclose(selected, sort_indices_lexiographically(expected, bkd))
        assert adaptive.ncandidates() == 0
        # Each step adds the mean |value|, here the level of the refined
        # index: 1 + 1 + 2 + 2 + 2.
        bkd.assert_allclose(bkd.asarray([adaptive.error()]), bkd.asarray([8.0]))
        assert adaptive.step_samples() is None

    def test_refine_to_tolerance_stops_below_tolerance(
        self, bkd: Backend[Array]
    ) -> None:
        adaptive = _refinement(bkd, max_level=2)
        adaptive.initialize()
        # The error after the first step is 1, below a tolerance of 1.5.
        adaptive.refine_to_tolerance(_level_sum(bkd), tolerance=1.5)
        assert adaptive.nselected() == 2
        bkd.assert_allclose(bkd.asarray([adaptive.error()]), bkd.asarray([1.0]))
