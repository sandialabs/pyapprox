"""Golden regression tests pinning adaptive refinement order.

These tests assert the exact sequence of subspace indices promoted from
candidate to selected, as literal tuples. Refactoring the fitter must
leave the chosen sequence untouched, and a literal sequence is what
makes an unintended reordering visible.

A failure is meaningful only once a tie is ruled out. The targets are
Genz oscillatory with decaying coefficients, which keeps the
per-subspace errors distinct while the target is still being resolved.
Confirm any diff is a genuine tie before updating a literal.

A diff that is not a tie means refinement now prefers a different
subspace. Update the literals only once that change is understood and
wanted; otherwise the pinned order follows whatever the code does and
these tests stop catching anything.

Only the first ``_NCOMPARED`` promotions are asserted; the recorded
sequences run longer so the cut can be moved without re-recording.
"""

from typing import Dict, List, Tuple

import pytest

from pyapprox.multiindex import (
    ClenshawCurtisGrowthRule,
    CompositeCriteria,
    LinearGrowthRule,
    Max1DLevelsCriteria,
    MaxLevelCriteria,
)
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.sparsegrids.adaptive_fitter import (
    MultiFidelityAdaptiveSparseGridFitter,
    SingleFidelityAdaptiveSparseGridFitter,
)
from pyapprox.surrogates.sparsegrids.basis_factory import (
    ClenshawCurtisLagrangeFactory,
    GaussLagrangeFactory,
    LejaLagrangeFactory,
    canonical_leja_sequence,
)
from pyapprox.surrogates.sparsegrids.cost_model import (
    ExponentialConfigCostModel,
)
from pyapprox.surrogates.sparsegrids.error_indicators import (
    L2GlobalSurplusIndicator,
    L2SurplusIndicator,
    SummedSubspaceVarianceIndicator,
)
from pyapprox.surrogates.sparsegrids.subspace_factory import (
    TensorProductSubspaceFactory,
)
from pyapprox_benchmarks.quadrature.genz import GenzOscillatoryBenchmark

# Sample budget per run. Large enough that the order is non-trivial,
# small enough that these stay fast tests.
_BUDGET = 60

# Promotions to compare. Beyond roughly 40 subspaces the 2D Leja cases
# resolve the target to machine precision, and every remaining
# candidate's surplus is a few multiples of eps. Candidates then tie
# exactly --- two were observed with bit-identical priorities of
# 5.55e-16 --- so which one the queue returns is decided by summation
# order rather than by refinement. Comparing only the prefix keeps these
# tests measuring the choice of subspace instead of floating-point
# associativity.
_NCOMPARED = 40

_INDICATORS = {
    "l2": L2SurplusIndicator,
    "l2global": L2GlobalSurplusIndicator,
    "variance": SummedSubspaceVarianceIndicator,
}


def _nsamples(fitter) -> int:
    """Unique samples held, for either fitter flavour.

    The single-fidelity wrapper returns an array; the multi-fidelity
    fitter returns one array per config, and the budget counts every
    evaluation regardless of which fidelity paid for it.
    """
    samples = fitter.get_samples("all")
    if isinstance(samples, dict):
        return sum(s.shape[1] for s in samples.values())
    return samples.shape[1]


def _selected_sequence(
    fitter,
    target,
    budget: int,
) -> List[Tuple[int, ...]]:
    """Refine to a sample budget, returning promotions in order.

    Promotion happens inside ``step_samples``, which moves the chosen
    candidate into the selected set before returning that candidate's new
    samples. Snapshotting around that call — not around ``step_values`` —
    is what makes the newly selected index visible.

    A single ``step_samples`` can promote more than one subspace: when a
    promoted candidate has no admissible neighbors the fitter promotes
    the next one immediately, without asking for evaluations. Appending
    every newly selected key preserves that.
    """
    seen: List[Tuple[int, ...]] = []

    def snapshot() -> List[Tuple[int, ...]]:
        indices = fitter.get_selected_indices()
        return [tuple(int(v) for v in indices[:, j]) for j in range(indices.shape[1])]

    known = set(snapshot())
    while True:
        samples = fitter.step_samples()
        if samples is None:
            break
        for key in snapshot():
            if key not in known:
                known.add(key)
                seen.append(key)
        fitter.step_values(target(samples))
        if _nsamples(fitter) >= budget:
            break
    return seen


def _build_sf_fitter(
    bkd,
    nvars: int,
    constructor,
    indicator_name: str,
):
    """Build a single-fidelity fitter and its Genz oscillatory target."""
    marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(nvars)]
    if constructor is LejaLagrangeFactory:
        # The dimensions are identical, so they share one sequence.
        sequence = canonical_leja_sequence(marginals[0], bkd)
        factories = [LejaLagrangeFactory(m, bkd, sequence=sequence) for m in marginals]
    else:
        factories = [constructor(m, bkd) for m in marginals]
    # Clenshaw-Curtis points are only nested under its own doubling rule;
    # pairing it with a linear rule asks the factory for point counts its
    # nested sequence cannot supply.
    #
    # Leja takes two points per level rather than one. A single new Leja
    # point can land where the rule already integrates exactly, taking
    # essentially none of the quadrature weight, and a quantity computed
    # from the rule is then unchanged by adding it: the variance
    # indicator scores that candidate as zero error and never refines
    # the dimension. Adding a pair avoids it, and keeps these sequences
    # measuring the choice of subspace rather than that pathology.
    if constructor is ClenshawCurtisLagrangeFactory:
        growth = ClenshawCurtisGrowthRule()
    elif constructor is LejaLagrangeFactory:
        growth = LinearGrowthRule(scale=2, shift=1)
    else:
        growth = LinearGrowthRule(scale=1, shift=1)
    tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
    # Deliberately non-binding: the sample budget stops the loop.
    admis = MaxLevelCriteria(max_level=20, pnorm=1.0, bkd=bkd)
    fitter = SingleFidelityAdaptiveSparseGridFitter(
        bkd,
        tp_factory,
        admis,
        error_indicator=_INDICATORS[indicator_name](bkd),
    )
    benchmark = GenzOscillatoryBenchmark(bkd, nvars, "quadratic")
    return fitter, benchmark.problem().function()


def _build_mf_fitter(bkd, indicator_name: str):
    """Build a 2D-physical, 1-config-var fitter and its model hierarchy.

    Fidelity alpha perturbs the Genz oscillatory target by a phase shift
    that shrinks with alpha, so the coarse model is cheap but biased and
    the fine model is exact. With ``ExponentialConfigCostModel`` the
    cost-weighted priority has to trade physical refinement against
    buying a better fidelity, which is the interaction the config
    dimension exists to exercise.
    """
    nvars = 2
    marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(nvars)]
    factories = [GaussLagrangeFactory(m, bkd) for m in marginals]
    growth = LinearGrowthRule(scale=1, shift=1)
    tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
    max_config_level = 1
    # One entry per index dimension: the physical caps are deliberately
    # loose, since the sample budget stops the loop, while the trailing
    # config cap keeps the hierarchy to two fidelities.
    max_1d = bkd.asarray([20] * nvars + [max_config_level], dtype=bkd.index_dtype())
    admis = CompositeCriteria(
        MaxLevelCriteria(max_level=20, pnorm=1.0, bkd=bkd),
        Max1DLevelsCriteria(max_1d, bkd),
    )
    fitter = MultiFidelityAdaptiveSparseGridFitter(
        bkd,
        tp_factory,
        admis,
        nconfig_vars=1,
        error_indicator=_INDICATORS[indicator_name](bkd),
        cost_model=ExponentialConfigCostModel(base=10.0),
    )

    exact = GenzOscillatoryBenchmark(bkd, nvars, "quadratic")
    exact_fn = exact.problem().function()

    def _model_for(alpha: int):
        # alpha = 1 is the exact target; alpha = 0 is phase-shifted.
        bias = 0.0 if alpha == max_config_level else 0.15

        def model(samples):
            return exact_fn(samples) + bias * bkd.cos(samples[:1, :])

        return model

    models = {(alpha,): _model_for(alpha) for alpha in range(max_config_level + 1)}

    def target(sample_dict):
        return {cfg: models[cfg](s) for cfg, s in sample_dict.items()}

    return fitter, target


# Recorded multi-fidelity sequences, keyed by indicator. The full index
# is [physical_0, physical_1, config]; a trailing 1 is a fidelity
# purchase rather than a physical refinement.
_GOLDEN_MF: Dict[str, List[Tuple[int, ...]]] = {
    "l2": [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (3, 0, 0),
        (0, 2, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (3, 0, 1),
        (3, 1, 0),
        (0, 3, 0),
    ],
    "l2global": [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (3, 0, 0),
        (0, 2, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (3, 0, 1),
        (0, 3, 0),
    ],
    "variance": [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (2, 0, 1),
        (0, 2, 0),
        (3, 0, 0),
        (2, 1, 0),
        (1, 2, 0),
        (3, 0, 1),
        (4, 0, 0),
    ],
}


# Recorded sequences, keyed by (basis name, indicator, nvars).
# Captured from the pre-rewrite implementation; see module docstring.
_GOLDEN: Dict[Tuple[str, str, int], List[Tuple[int, ...]]] = {
    ("gauss", "l2", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (3, 0),
        (0, 2),
        (2, 1),
        (1, 2),
        (4, 0),
        (3, 1),
        (0, 3),
    ],
    ("gauss", "l2", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (3, 0, 0),
        (2, 1, 0),
        (0, 1, 1),
    ],
    ("gauss", "l2global", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
        (3, 0),
        (2, 1),
        (1, 2),
        (4, 0),
        (0, 3),
    ],
    ("gauss", "l2global", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (2, 0, 0),
        (0, 0, 1),
        (1, 1, 0),
        (0, 2, 0),
        (1, 0, 1),
        (3, 0, 0),
        (2, 1, 0),
        (0, 0, 2),
    ],
    ("gauss", "variance", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
        (2, 1),
        (3, 0),
        (1, 2),
        (4, 0),
        (3, 1),
        (2, 2),
    ],
    ("gauss", "variance", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (0, 1, 1),
        (2, 1, 0),
        (3, 0, 0),
    ],
    ("leja", "l2", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 0),
        (2, 1),
        (0, 2),
        (3, 0),
        (1, 2),
        (3, 1),
        (2, 2),
        (4, 0),
        (0, 3),
        (1, 3),
        (4, 1),
        (3, 2),
        (2, 3),
    ],
    ("leja", "l2", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (2, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 0),
        (0, 2, 0),
        (2, 0, 1),
    ],
    ("leja", "l2global", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 0),
        (2, 1),
        (0, 2),
        (1, 2),
        (3, 0),
        (3, 1),
        (2, 2),
        (4, 0),
        (0, 3),
        (1, 3),
        (4, 1),
        (3, 2),
        (2, 3),
    ],
    ("leja", "l2global", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (2, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 0),
        (2, 0, 1),
        (0, 2, 0),
    ],
    ("leja", "variance", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (3, 0),
        (0, 2),
        (2, 1),
        (1, 2),
        (4, 0),
        (3, 1),
        (0, 3),
        (2, 2),
        (1, 3),
        (5, 0),
        (4, 1),
    ],
    ("leja", "variance", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (2, 0, 0),
        (0, 0, 1),
        (1, 1, 0),
        (3, 0, 0),
        (1, 0, 1),
        (0, 2, 0),
        (2, 1, 0),
        (0, 1, 1),
        (2, 0, 1),
    ],
    ("clenshaw_curtis", "l2", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 0),
        (2, 1),
        (0, 2),
        (1, 2),
        (3, 0),
        (3, 1),
        (2, 2),
        (0, 3),
    ],
    ("clenshaw_curtis", "l2", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (2, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 0),
        (0, 2, 0),
        (2, 0, 1),
    ],
    ("clenshaw_curtis", "l2global", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 0),
        (2, 1),
        (0, 2),
        (1, 2),
        (3, 0),
        (3, 1),
        (2, 2),
        (0, 3),
    ],
    ("clenshaw_curtis", "l2global", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (2, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 0),
        (2, 0, 1),
        (0, 2, 0),
    ],
    ("clenshaw_curtis", "variance", 2): [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
        (2, 1),
        (3, 0),
        (1, 2),
        (2, 2),
        (3, 1),
        (0, 3),
    ],
    ("clenshaw_curtis", "variance", 3): [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (2, 0, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (2, 1, 0),
        (0, 1, 1),
        (3, 0, 0),
    ],
}


class TestGoldenRefinementOrder:
    """Pin the promotion order for each rule/indicator combination."""

    @pytest.mark.parametrize(
        "basis_name,constructor",
        [
            ("gauss", GaussLagrangeFactory),
            ("leja", LejaLagrangeFactory),
            ("clenshaw_curtis", ClenshawCurtisLagrangeFactory),
        ],
    )
    @pytest.mark.parametrize("indicator_name", ["l2", "l2global", "variance"])
    @pytest.mark.parametrize("nvars", [2, 3])
    def test_selected_sequence(
        self,
        numpy_bkd,
        basis_name: str,
        constructor,
        indicator_name: str,
        nvars: int,
    ) -> None:
        """The promotion order matches the recorded sequence."""
        key = (basis_name, indicator_name, nvars)
        fitter, target = _build_sf_fitter(numpy_bkd, nvars, constructor, indicator_name)
        sequence = _selected_sequence(fitter, target, _BUDGET)
        expected = _GOLDEN[key]
        assert sequence[:_NCOMPARED] == expected[:_NCOMPARED]


class TestGoldenMultiFidelityRefinementOrder:
    """Pin the promotion order when a config dimension is present.

    The config dimension is where the cost model enters the priority, so
    it exercises a path the single-fidelity cases cannot: the fitter has
    to weigh refining the physical grid against buying a higher fidelity.
    Phase 3 of the rewrite changes how coefficients are tracked for full
    indices that include config dims, which is exactly what this pins.
    """

    @pytest.mark.parametrize("indicator_name", ["l2", "l2global", "variance"])
    def test_selected_sequence(self, numpy_bkd, indicator_name: str) -> None:
        """The promotion order matches the recorded sequence."""
        fitter, target = _build_mf_fitter(numpy_bkd, indicator_name)
        sequence = _selected_sequence(fitter, target, _BUDGET)
        expected = _GOLDEN_MF[indicator_name]
        assert sequence[:_NCOMPARED] == expected[:_NCOMPARED]

    def test_config_dimension_is_exercised(self, numpy_bkd) -> None:
        """The recorded runs actually buy fidelity, not just refine.

        A sequence that never raised the config level would pin nothing
        about multi-fidelity behavior, so assert the premise rather than
        trusting the literals to keep covering it.
        """
        for sequence in _GOLDEN_MF.values():
            assert any(key[-1] > 0 for key in sequence)
            assert any(key[-1] == 0 and sum(key) > 0 for key in sequence)
