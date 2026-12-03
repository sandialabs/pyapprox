"""Tests for SingleFidelityAdaptiveSparseGridFitter.

Tests verify that adaptive refinement converges for polynomial targets,
recovers anisotropic index sets without over-refinement, and correctly
handles additive functions and variance-based refinement.

Tests run on both NumPy and PyTorch backends.
"""

from typing import Callable, List

import numpy as np
import pytest

from pyapprox.functions.fromcallable.function import (
    FunctionFromCallable,
)
from pyapprox.multiindex import (
    ClenshawCurtisGrowthRule,
    LinearGrowthRule,
    MaxLevelCriteria,
)
from pyapprox.polynomials.univariate.piecewisepoly import PiecewiseQuadratic
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.surrogates.sparsegrids.adaptive_fitter import (
    SingleFidelityAdaptiveSparseGridFitter,
)
from pyapprox.surrogates.sparsegrids.basis_factory import (
    ClenshawCurtisLagrangeFactory,
    GaussLagrangeFactory,
    PiecewiseFactory,
)
from pyapprox.surrogates.sparsegrids.combination_surrogate import (
    CombinationSurrogate,
)
from pyapprox.surrogates.sparsegrids.error_indicators import (
    L2SurplusIndicator,
    SummedSubspaceVarianceIndicator,
)
from pyapprox.surrogates.sparsegrids.isotropic_fitter import (
    IsotropicSparseGridFitter,
)
from pyapprox.surrogates.sparsegrids.statistics.moments import (
    PCEMoments,
    QuadratureMoments,
)
from pyapprox.surrogates.sparsegrids.subspace_factory import (
    TensorProductSubspaceFactory,
)
from tests._helpers.markers import slow_test, slower_test
from tests._helpers.sparsegrids_helpers import (
    GROWTH_RULES,
    BasisFactoryConstructor,
    compute_required_sg_subspaces,
    create_additive_pce,
    create_anisotropic_pce,
    create_test_joint,
    create_test_pce,
    get_required_sg_levels,
    leja_constructor_for,
)

# =============================================================================
# Core functionality tests
# =============================================================================


class TestAdaptiveFitter:
    """Core tests for SingleFidelityAdaptiveSparseGridFitter."""

    def _make_fitter(self, bkd, nvars=2, max_level=3):
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * nvars
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
        return SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory, admis)

    def test_convergence_on_polynomial(self, bkd) -> None:
        """Adaptive grid converges for polynomial target."""
        fitter = self._make_fitter(bkd, nvars=2, max_level=3)

        def poly_func(samples):
            x, y = samples[0, :], samples[1, :]
            return bkd.reshape(x**2 + y**2, (1, -1))

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, 2, poly_func, bkd), tol=1e-12
        )

        np.random.seed(123)
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        from pyapprox.probability import IndependentJoint

        joint = IndependentJoint([marginal, marginal], bkd)
        test_pts = joint.rvs(20)

        expected = poly_func(test_pts)
        actual = result.surrogate(test_pts)
        bkd.assert_allclose(actual, expected, rtol=1e-10)

    @pytest.mark.slow_on("TorchBkd")
    def test_3d_adaptive_grid(self, bkd) -> None:
        """3D adaptive grid converges for linear target."""
        fitter = self._make_fitter(bkd, nvars=3, max_level=2)

        def linear_func(samples):
            return bkd.reshape(samples[0, :] + samples[1, :] + samples[2, :], (1, -1))

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, 3, linear_func, bkd), tol=1e-12
        )

        test_pts = bkd.asarray([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        bkd.assert_allclose(
            result.surrogate(test_pts), linear_func(test_pts), rtol=1e-10
        )

    def test_result_is_adaptive_result(self, bkd) -> None:
        """Result has AdaptiveSparseGridFitResult fields."""
        fitter = self._make_fitter(bkd, nvars=2, max_level=2)

        def func(s):
            return bkd.reshape(s[0, :] + s[1, :], (1, -1))

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, 2, func, bkd), tol=1e-12
        )

        assert isinstance(result.surrogate, CombinationSurrogate)
        assert isinstance(result.nsamples, int)
        assert result.nsamples > 0
        assert isinstance(result.error, float)
        assert isinstance(result.nsteps, int)
        assert isinstance(result.converged, bool)

    def test_step_samples_values_pattern(self, bkd) -> None:
        """Test the step_samples/step_values manual pattern."""
        fitter = self._make_fitter(bkd, nvars=2, max_level=3)

        def func(s):
            return bkd.reshape(s[0, :] ** 2 + s[1, :] ** 2, (1, -1))

        # First step
        samples = fitter.step_samples()
        assert samples is not None
        values = func(samples)
        fitter.step_values(values)

        # Second step
        samples2 = fitter.step_samples()
        assert samples2 is not None
        values2 = func(samples2)
        fitter.step_values(values2)

        # Should have a valid result
        result = fitter.result()
        assert isinstance(result.surrogate, CombinationSurrogate)


# =============================================================================
# Parametrized convergence tests
# =============================================================================

ADAPTIVE_CONFIGS = [
    ("2d_uniform_L3", "2d_uniform", 3),
    ("2d_gaussian_L4", "2d_gaussian", 4),
    ("2d_beta_L3", "2d_beta", 3),
    ("3d_uniform_L2", "3d_uniform", 2),
]


class TestAdaptiveConvergence:
    """Parametrized convergence tests for adaptive fitter."""

    @pytest.mark.parametrize("name,joint_config,max_level", ADAPTIVE_CONFIGS)
    def test_adaptive_converges_to_pce(
        self, name: str, joint_config: str, max_level: int, bkd
    ) -> None:
        """Adaptive grid converges to PCE for polynomial target."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, max_level, nqoi=1, bkd=bkd)

        factories = [GaussLagrangeFactory(m, bkd) for m in joint.marginals()]
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory, admis)

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=50,
        )

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(result.surrogate(test_pts), pce(test_pts), rtol=1e-8)


# =============================================================================
# Mean/Variance matching tests
# =============================================================================


class TestAdaptiveMoments:
    """Tests that adaptive SG mean/variance match PCE."""

    def _build_converged_fitter(self, bkd, nqoi=1):
        """Build an adaptive fitter converged on a PCE target."""
        joint = create_test_joint("2d_uniform", bkd)
        pce = create_test_pce(joint, level=3, nqoi=nqoi, bkd=bkd)

        factories = [GaussLagrangeFactory(m, bkd) for m in joint.marginals()]
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=4, pnorm=1.0, bkd=bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory, admis)

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(nqoi, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=50,
        )
        return result, pce, joint

    def test_adaptive_mean_matches_pce(self, bkd) -> None:
        """Adaptive SG mean matches PCE mean."""
        result, pce, joint = self._build_converged_fitter(bkd, nqoi=2)
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            pce.mean(),
            rtol=1e-8,
        )

    def test_adaptive_variance_matches_pce(self, bkd) -> None:
        """Adaptive SG variance matches PCE variance.

        The assertion is about the surrogate's true variance, so it uses
        PCEMoments; the sparse-grid rule applied to f^2 answers a
        different question.
        """
        result, pce, joint = self._build_converged_fitter(bkd, nqoi=2)
        bkd.assert_allclose(
            PCEMoments(
                result.surrogate, create_bases_1d(joint.marginals(), bkd)
            ).variance(),
            pce.variance(),
            rtol=1e-6,
        )


# =============================================================================
# Anisotropic index set recovery
# =============================================================================


def _clenshaw_curtis_for(joint_config: str) -> BasisFactoryConstructor:
    """Clenshaw-Curtis factories hold no shared state; any config."""
    return ClenshawCurtisLagrangeFactory


# The last element makes each test's constructor from its joint config,
# so Leja dimensions share a sequence only within one test.
ANISOTROPIC_CONFIGS = [
    (
        "2d_aniso_31_leja",
        "2d_uniform",
        [3, 1],
        None,
        "linear_1_1",
        leja_constructor_for,
    ),
    (
        "3d_aniso_312_leja",
        "3d_uniform",
        [3, 1, 2],
        None,
        "linear_1_1",
        leja_constructor_for,
    ),
    (
        "2d_aniso_31_cc",
        "2d_uniform",
        [3, 1],
        None,
        "clenshaw_curtis",
        _clenshaw_curtis_for,
    ),
    (
        "3d_aniso_312_cc",
        "3d_uniform",
        [3, 1, 2],
        None,
        "clenshaw_curtis",
        _clenshaw_curtis_for,
    ),
]


class TestAdaptiveAnisotropicRecovery:
    """Tests that adaptive SG recovers anisotropic index sets.

    Requires nested quadrature (Leja or Clenshaw-Curtis) for stable
    hierarchical surpluses.
    """

    @pytest.mark.parametrize(
        "name,joint_config,max_levels_1d,total_degree,growth_type,make_constructor",
        ANISOTROPIC_CONFIGS,
    )
    @slow_test
    def test_recovers_anisotropic_index_set(
        self,
        name: str,
        joint_config: str,
        max_levels_1d: List[int],
        total_degree,
        growth_type: str,
        make_constructor: Callable[[str], BasisFactoryConstructor],
        bkd,
    ) -> None:
        """Adaptive SG recovers required subspaces without over-refinement."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_anisotropic_pce(
            joint, max_levels_1d, total_degree, nqoi=1, bkd=bkd
        )

        pce_indices = pce.get_indices()
        max_total_degree = max(
            int(bkd.to_numpy(bkd.sum(pce_indices[:, j])))
            for j in range(pce_indices.shape[1])
        )
        max_level = max_total_degree + 2

        growth = GROWTH_RULES[growth_type]
        constructor = make_constructor(joint_config)
        factories = [constructor(m, bkd) for m in joint.marginals()]
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory, admis)

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=100,
        )

        # Verify exact interpolation
        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(result.surrogate(test_pts), pce(test_pts), rtol=1e-10)

        # Verify no over-refinement. Ask for the *selected* subspaces:
        # result.indices also carries the candidate frontier, which sits
        # a level beyond whatever was selected and so is always one
        # level past the bound below. The allowance is +1 because a
        # downward-closed selected set must contain one probe beyond
        # the required set in each direction -- that probe is how the
        # fitter learns the direction is exhausted. Anything further is
        # work the target function did not require.
        required_sg = compute_required_sg_subspaces(pce_indices, growth, bkd)
        selected_sg = fitter.get_selected_indices()
        nvars = selected_sg.shape[0]

        max_required = bkd.asarray(
            [int(bkd.to_numpy(bkd.max(required_sg[d, :]))) for d in range(nvars)]
        )

        for j in range(selected_sg.shape[1]):
            sel_idx = selected_sg[:, j]
            for d in range(nvars):
                sel_level = int(bkd.to_numpy(sel_idx[d]))
                max_req = int(bkd.to_numpy(max_required[d]))
                assert sel_level <= max_req + 1, f"Over-refinement in dim {d}"

        # The per-dimension bound above is necessary but not sufficient:
        # a fitter selecting the whole box up to max_req + 1 in every
        # dimension would satisfy it while doing far more work than the
        # target needs. Count the subspaces as well. Everything required
        # must be selected, and beyond that only the probes that prove a
        # direction exhausted -- at most one per dimension, since a
        # single probe in each is enough to read a zero surplus there.
        selected_set = {
            tuple(int(v) for v in bkd.to_numpy(selected_sg[:, j]))
            for j in range(selected_sg.shape[1])
        }
        required_set = {
            tuple(int(v) for v in bkd.to_numpy(required_sg[:, j]))
            for j in range(required_sg.shape[1])
        }
        missing = required_set - selected_set
        assert not missing, f"Required subspaces not selected: {sorted(missing)}"
        extra = selected_set - required_set
        assert len(extra) <= nvars, (
            f"Selected {len(extra)} subspaces beyond the required "
            f"{len(required_set)}, more than one probe per dimension: "
            f"{sorted(extra)}"
        )


# =============================================================================
# Additive function recovery
# =============================================================================

ADDITIVE_CONFIGS = [
    ("2d_add_32_leja", "2d_uniform", [3, 2], "linear_1_1", leja_constructor_for),
    ("3d_add_324_leja", "3d_uniform", [3, 2, 4], "linear_1_1", leja_constructor_for),
    (
        "2d_add_32_cc",
        "2d_uniform",
        [3, 2],
        "clenshaw_curtis",
        _clenshaw_curtis_for,
    ),
]


@slower_test
class TestAdaptiveAdditiveRecovery:
    """Tests that additive functions only refine 1D subspaces.

    Requires nested quadrature (Leja or CC) for stable surpluses.
    """

    @pytest.mark.parametrize(
        "name,joint_config,max_levels_1d,growth_type,make_constructor",
        ADDITIVE_CONFIGS,
    )
    def test_additive_function_no_cross_terms(
        self,
        name: str,
        joint_config: str,
        max_levels_1d: List[int],
        growth_type: str,
        make_constructor: Callable[[str], BasisFactoryConstructor],
        bkd,
    ) -> None:
        """Additive function recovers 1D subspaces only."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_additive_pce(joint, max_levels_1d, nqoi=1, bkd=bkd)

        growth = GROWTH_RULES[growth_type]
        required_levels = get_required_sg_levels(max_levels_1d, growth)
        max_level = max(required_levels) + 2

        constructor = make_constructor(joint_config)
        factories = [constructor(m, bkd) for m in joint.marginals()]
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory, admis)

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=100,
        )

        # Verify exact interpolation
        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(result.surrogate(test_pts), pce(test_pts), rtol=1e-10)

        # Verify structure: multi-dim subspaces should be level 1 only
        sg_indices = result.indices
        for j in range(sg_indices.shape[1]):
            idx = sg_indices[:, j]
            nonzero_count = int(bkd.to_numpy(bkd.sum(idx > 0)))
            if nonzero_count >= 2:
                active_levels = idx[idx > 0]
                assert bkd.to_bool(bkd.all(active_levels == 1)), (
                    f"Multi-dim subspace {bkd.to_numpy(idx)} "
                    "has levels > 1 (over-refinement of cross-terms)"
                )


# =============================================================================
# Variance refinement tests
# =============================================================================


class TestAdaptiveVarianceRefinement:
    """End-to-end tests with SummedSubspaceVarianceIndicator."""

    def test_adaptive_with_variance_refinement(self, bkd) -> None:
        """Adaptive SG converges using variance-based refinement."""
        joint = create_test_joint("2d_uniform", bkd)
        pce = create_test_pce(joint, level=3, nqoi=1, bkd=bkd)

        factories = [GaussLagrangeFactory(m, bkd) for m in joint.marginals()]
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=4, pnorm=1.0, bkd=bkd)
        indicator = SummedSubspaceVarianceIndicator(bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(
            bkd, tp_factory, admis, error_indicator=indicator
        )

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(1, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=50,
        )

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(result.surrogate(test_pts), pce(test_pts), rtol=1e-8)
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            pce.mean(),
            rtol=1e-8,
        )
        bkd.assert_allclose(
            PCEMoments(
                result.surrogate, create_bases_1d(joint.marginals(), bkd)
            ).variance(),
            pce.variance(),
            rtol=1e-6,
        )

    def test_variance_refinement_multi_qoi(self, bkd) -> None:
        """Variance refinement with multiple QoIs."""
        joint = create_test_joint("2d_uniform", bkd)
        pce = create_test_pce(joint, level=3, nqoi=2, bkd=bkd)

        factories = [GaussLagrangeFactory(m, bkd) for m in joint.marginals()]
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=4, pnorm=1.0, bkd=bkd)
        indicator = SummedSubspaceVarianceIndicator(bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(
            bkd, tp_factory, admis, error_indicator=indicator
        )

        result = fitter.refine_to_tolerance(
            FunctionFromCallable(2, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-12,
            max_steps=50,
        )

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(result.surrogate(test_pts), pce(test_pts), rtol=1e-8)


# =============================================================================
# Adaptive recovers isotropic
# =============================================================================


class TestAdaptiveRecoversIsotropic:
    """Test that adaptive grid recovers same result as isotropic grid."""

    def test_recovers_isotropic(self, bkd) -> None:
        """Adaptive fitter with MaxLevel recovers isotropic fitter result."""
        level = 2
        joint = create_test_joint("2d_uniform", bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)

        factories = [GaussLagrangeFactory(m, bkd) for m in joint.marginals()]
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)

        # Build isotropic
        iso_fitter = IsotropicSparseGridFitter(bkd, tp_factory, level)
        iso_samples = iso_fitter.get_samples()
        iso_result = iso_fitter.fit(pce(iso_samples))

        # Build adaptive with MaxLevel at same level
        admis = MaxLevelCriteria(max_level=level, pnorm=1.0, bkd=bkd)
        tp_factory2 = TensorProductSubspaceFactory(bkd, factories, growth)
        ada_fitter = SingleFidelityAdaptiveSparseGridFitter(bkd, tp_factory2, admis)
        ada_result = ada_fitter.refine_to_tolerance(
            FunctionFromCallable(1, joint.nvars(), lambda s: pce(s), bkd),
            tol=1e-14,
            max_steps=50,
        )

        # Both should give same evaluation
        np.random.seed(42)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(
            ada_result.surrogate(test_pts),
            iso_result.surrogate(test_pts),
            rtol=1e-10,
        )

        # Same mean and variance
        bkd.assert_allclose(
            QuadratureMoments(ada_result.surrogate).mean(),
            QuadratureMoments(iso_result.surrogate).mean(),
            rtol=1e-10,
        )
        # Equivalence of two grids, not a claim about the true variance,
        # so the rule's own second moment is what to compare.
        bkd.assert_allclose(
            QuadratureMoments(ada_result.surrogate).variance(),
            QuadratureMoments(iso_result.surrogate).variance(),
            rtol=1e-8,
        )


# =============================================================================
# Separable-function regression test
# =============================================================================


class TestSeparableFunctionRefinement:
    """Regression test for surplus indicator on separable non-smooth targets.

    Covers the pathology that motivated making L2SurplusIndicator the
    default: f(z1, z2) = sign(z1 - 0.2) + 0.3*z2 has a jump in z1 and a
    linear z2 component. Under L2GlobalSurplusIndicator the greedy
    selector refines only z1 because the jump's O(1) surplus dilutes
    the z2 indicator. L2SurplusIndicator normalises by new samples +
    cost, so the cheap z2 refinement gets selected and the RMSE plateau
    at 0.3/sqrt(3) is eliminated.
    """

    def _run_adaptive(self, bkd, indicator, max_cost=300, max_level=8):
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [
            PiecewiseFactory(marginal, bkd, PiecewiseQuadratic) for _ in range(2)
        ]
        growth = ClenshawCurtisGrowthRule()
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
        fitter = SingleFidelityAdaptiveSparseGridFitter(
            bkd, tp_factory, admis, error_indicator=indicator
        )

        def target(samples):
            z1, z2 = samples[0], samples[1]
            return bkd.reshape(bkd.sign(z1 - 0.2) + 0.3 * z2, (1, -1))

        while True:
            new = fitter.step_samples()
            if new is None:
                break
            fitter.step_values(target(new))
            if fitter.cumulative_cost() >= max_cost:
                break
        return fitter

    @slow_test
    def test_surplus_indicator_refines_z2(self, bkd) -> None:
        """L2SurplusIndicator selects (0,1) early and refines z2 at least once."""
        fitter = self._run_adaptive(bkd, L2SurplusIndicator(bkd))

        selected = np.asarray(bkd.to_numpy(fitter.get_selected_indices())).astype(int)
        # At least one selected index must have l2 > 0 (z2 was refined).
        assert (selected[1] > 0).any(), (
            f"L2SurplusIndicator failed to refine z2; selected = {selected.T.tolist()}"
        )

    @slow_test
    def test_surplus_indicator_beats_plateau(self, bkd) -> None:
        """RMSE with L2SurplusIndicator drops well below 0.3/sqrt(3) floor."""
        fitter = self._run_adaptive(bkd, L2SurplusIndicator(bkd), max_cost=400)

        # Monte Carlo RMSE against the true function.
        np.random.seed(0)
        test_np = np.random.uniform(-1.0, 1.0, (2, 2000))
        test_samples = bkd.asarray(test_np)

        def target(samples):
            z1, z2 = samples[0], samples[1]
            return bkd.reshape(bkd.sign(z1 - 0.2) + 0.3 * z2, (1, -1))

        true_vals = bkd.to_numpy(target(test_samples))[0]
        approx = bkd.to_numpy(fitter.result().surrogate(test_samples))[0]
        rmse = float(np.sqrt(np.mean((true_vals - approx) ** 2)))

        plateau = 0.3 / np.sqrt(3.0)
        assert rmse < 0.5 * plateau, (
            f"RMSE {rmse:.4f} did not beat half the z2-plateau floor "
            f"({0.5 * plateau:.4f})"
        )
