"""Tests for IsotropicSparseGridFitter + CombinationSurrogate.

Tests that the new fitter API produces exact interpolation and integration
for functions that can be exactly represented by the sparse grid.

Tests run on both NumPy and PyTorch backends using parametrized configs
across different dimensions, basis types (Gauss, Leja, Clenshaw-Curtis,
piecewise), and marginal distributions.
"""

import pickle
from typing import List

import numpy as np
import pytest

from pyapprox.multiindex import (
    LinearGrowthRule,
)
from pyapprox.probability import (
    IndependentJoint,
    UniformMarginal,
)
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.surrogates.affine.protocols import (
    IndexGrowthRuleProtocol,
)
from pyapprox.surrogates.sparsegrids import is_downward_closed
from pyapprox.surrogates.sparsegrids.basis_factory import (
    BasisFactoryProtocol,
    ClenshawCurtisLagrangeFactory,
    GaussLagrangeFactory,
    LejaLagrangeFactory,
)
from pyapprox.surrogates.sparsegrids.combination_surrogate import (
    CombinationSurrogate,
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
from tests._helpers.markers import slow_test, slower_test, slowest_test
from tests._helpers.sparsegrids_helpers import (
    BASIS_TYPE_CONFIGS,
    GROWTH_RULES,
    BasisFactoryConstructor,
    _get_default_growth_rule,
    create_smooth_test_function,
    create_test_joint,
    create_test_pce,
    leja_constructor_for,
    piecewise_cubic_factory,
    piecewise_linear_factory,
    piecewise_quadratic_factory,
)

# =============================================================================
# Parametrized test configurations
# =============================================================================

# Gauss interpolation: (name, joint_config, level)
GAUSS_INTERPOLATION_CONFIGS = [
    ("2d_uniform_L1", "2d_uniform", 1),
    ("2d_uniform_L2", "2d_uniform", 2),
    ("2d_gaussian_L2", "2d_gaussian", 2),
    ("2d_beta_L2", "2d_beta", 2),
    ("2d_gamma_L2", "2d_gamma", 2),
    ("2d_mixed_ug_L3", "2d_mixed_ug", 3),
    ("3d_uniform_L2", "3d_uniform", 2),
    ("3d_mixed_L2", "3d_mixed", 2),
]

# Leja interpolation: bounded marginals only
LEJA_INTERPOLATION_CONFIGS = [
    ("2d_uniform_L1", "2d_uniform", 1),
    ("2d_uniform_L2", "2d_uniform", 2),
    ("2d_beta_L2", "2d_beta", 2),
    ("2d_mixed_ub_L2", "2d_mixed_ub", 2),
    ("3d_uniform_L2", "3d_uniform", 2),
]

# Clenshaw-Curtis interpolation: uniform marginals only (the factory
# refuses any other marginal, since its weights are uniform)
CC_INTERPOLATION_CONFIGS = [
    ("2d_uniform_L1", "2d_uniform", 1),
    ("2d_uniform_L2", "2d_uniform", 2),
    ("3d_uniform_L2", "3d_uniform", 2),
]

# Gauss integration: (name, joint_config, level)
GAUSS_INTEGRATION_CONFIGS = [
    ("2d_uniform_L3", "2d_uniform", 3),
    ("2d_gaussian_L3", "2d_gaussian", 3),
    ("2d_beta_L3", "2d_beta", 3),
    ("2d_gamma_L3", "2d_gamma", 3),
    ("2d_mixed_ug_L4", "2d_mixed_ug", 4),
    ("2d_mixed_ub_L3", "2d_mixed_ub", 3),
    ("3d_uniform_L3", "3d_uniform", 3),
]

# Leja integration: bounded marginals only
LEJA_INTEGRATION_CONFIGS = [
    ("2d_uniform_L3", "2d_uniform", 3),
    ("2d_beta_L3", "2d_beta", 3),
    ("2d_mixed_ub_L3", "2d_mixed_ub", 3),
    ("3d_uniform_L3", "3d_uniform", 3),
]

# CC integration: uniform marginals only (CC quadrature weights assume
# uniform measure; beta/gamma PDF is not incorporated in the weights)
CC_INTEGRATION_CONFIGS = [
    ("2d_uniform_L3", "2d_uniform", 3),
    ("3d_uniform_L3", "3d_uniform", 3),
]

# Multi-QoI: (name, joint_config, level, nqoi)
MULTI_QOI_CONFIGS = [
    ("2d_uniform_L2_nqoi2", "2d_uniform", 2, 2),
    ("2d_uniform_L3_nqoi3", "2d_uniform", 3, 3),
    ("3d_uniform_L2_nqoi2", "3d_uniform", 2, 2),
]

# Piecewise interpolation: (name, joint_config, level, constructor, tol)
PIECEWISE_INTERPOLATION_CONFIGS = [
    ("2d_uniform_L8_linear", "2d_uniform", 8, piecewise_linear_factory, 1e-3),
    ("2d_beta_L8_linear", "2d_beta", 8, piecewise_linear_factory, 1e-3),
    ("2d_uniform_L8_quadratic", "2d_uniform", 8, piecewise_quadratic_factory, 1e-5),
    ("2d_uniform_L6_cubic", "2d_uniform", 6, piecewise_cubic_factory, 1e-5),
    ("2d_mixed_ub_L8_linear", "2d_mixed_ub", 8, piecewise_linear_factory, 1e-3),
]

# Mixed basis interpolation: (name, joint_config, level, constructors_per_dim)
MIXED_BASIS_INTERPOLATION_CONFIGS = [
    (
        "2d_gauss_pwlinear_L7",
        "2d_uniform",
        7,
        [GaussLagrangeFactory, piecewise_linear_factory],
    ),
    (
        "2d_cc_pwlinear_L7",
        "2d_uniform",
        7,
        [ClenshawCurtisLagrangeFactory, piecewise_linear_factory],
    ),
    (
        "2d_leja_pwcubic_L4",
        "2d_uniform",
        4,
        [LejaLagrangeFactory, piecewise_cubic_factory],
    ),
]

# Piecewise integration: (name, joint_config, level, constructor)
PIECEWISE_INTEGRATION_CONFIGS = [
    ("2d_uniform_L3_linear", "2d_uniform", 3, piecewise_linear_factory),
    ("2d_uniform_L3_quadratic", "2d_uniform", 3, piecewise_quadratic_factory),
    ("2d_uniform_L3_cubic", "2d_uniform", 3, piecewise_cubic_factory),
]

# Mixed basis integration: (name, joint_config, level, constructors_per_dim)
MIXED_BASIS_INTEGRATION_CONFIGS = [
    (
        "2d_gauss_pwlinear_L3",
        "2d_uniform",
        3,
        [GaussLagrangeFactory, piecewise_linear_factory],
    ),
    (
        "2d_cc_pwlinear_L3",
        "2d_uniform",
        3,
        [ClenshawCurtisLagrangeFactory, piecewise_linear_factory],
    ),
]


# =============================================================================
# Helper: create fitter from joint + basis factory constructor
# =============================================================================


def _create_fitter(
    joint,
    level,
    bkd,
    constructor=GaussLagrangeFactory,
    growth=None,
):
    """Create fitter with specified basis factory and optional growth rule."""
    factories = [constructor(m, bkd) for m in joint.marginals()]
    if growth is None:
        growth_name = None
        for config in BASIS_TYPE_CONFIGS:
            if config[1] is constructor:
                growth_name = config[2]
                break
        if growth_name is None:
            growth_name = "linear_1_1"
        growth = GROWTH_RULES[growth_name]
    factory = TensorProductSubspaceFactory(bkd, factories, growth)
    return IsotropicSparseGridFitter(bkd, factory, level)


def _create_fitter_mixed(
    joint,
    level,
    bkd,
    constructors,
):
    """Create fitter with a different basis factory per dimension."""
    factories_list: List[BasisFactoryProtocol] = [
        constructor(marginal, bkd)
        for marginal, constructor in zip(joint.marginals(), constructors)
    ]

    growth_rules: List[IndexGrowthRuleProtocol] = [
        _get_default_growth_rule(constructor) for constructor in constructors
    ]
    tp_factory = TensorProductSubspaceFactory(bkd, factories_list, growth_rules)
    return IsotropicSparseGridFitter(bkd, tp_factory, level)


# =============================================================================
# Core functionality tests
# =============================================================================


class TestIsotropicFitter:
    """Tests for IsotropicSparseGridFitter core functionality."""

    @slow_test
    def test_interpolation(self, bkd) -> None:
        """Test sparse grid interpolation via PCE with matching index set."""
        from scipy import stats

        from pyapprox.probability.univariate.scipy_continuous import (
            ScipyContinuousMarginal,
        )
        from pyapprox.surrogates.affine.expansions import (
            create_pce_from_marginals,
        )

        nvars = 2
        level = 3
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * nvars
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level)

        marginals = [UniformMarginal(-1.0, 1.0, bkd) for _ in range(nvars)]
        pce = create_pce_from_marginals(marginals, max_level=level, bkd=bkd, nqoi=1)
        nterms = pce.nterms()
        coefficients = bkd.asarray(
            [[0.5], [-0.3], [0.2], [0.1], [-0.15], [0.25]] + [[0.0]] * (nterms - 6)
        )
        pce.set_coefficients(coefficients[:nterms, :])

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        uniform_marginal = ScipyContinuousMarginal(stats.uniform(-1, 2), bkd)
        joint = IndependentJoint([uniform_marginal for _ in range(nvars)], bkd)
        np.random.seed(42)
        test_pts = joint.rvs(20)

        sg_result = surrogate(test_pts)
        expected = pce(test_pts)
        bkd.assert_allclose(sg_result, expected, rtol=1e-10)

    @pytest.mark.slow_on("TorchBkd")
    def test_surrogate_pickle_roundtrip(self, bkd) -> None:
        """Fitted surrogates must pickle for use with multiprocess tools."""
        nvars = 2
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * nvars
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level=3)

        samples = fitter.get_samples()
        values = samples[0:1, :] ** 2 + samples[1:2, :]
        surrogate = fitter.fit(values).surrogate

        np.random.seed(42)
        test_pts = bkd.asarray(np.random.uniform(-1, 1, (nvars, 7)))
        expected = surrogate(test_pts)

        restored = pickle.loads(pickle.dumps(surrogate))
        bkd.assert_allclose(restored(test_pts), expected, rtol=1e-14)

    def test_smolyak_coefficients_sum(self, bkd) -> None:
        """Test Smolyak coefficients sum to 1."""
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)

        for level in [1, 2, 3]:
            fitter = IsotropicSparseGridFitter(bkd, tp_factory, level)
            samples = fitter.get_samples()
            values = bkd.zeros((1, samples.shape[1]))
            result = fitter.fit(values)

            coefs = result.coefficients
            bkd.assert_allclose(
                bkd.asarray([float(bkd.sum(coefs))]),
                bkd.asarray([1.0]),
            )

    def test_result_nsamples(self, bkd) -> None:
        """Test that result.nsamples equals number of unique samples."""
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level=2)

        samples = fitter.get_samples()
        values = bkd.zeros((1, samples.shape[1]))
        result = fitter.fit(values)

        assert result.nsamples == samples.shape[1]

    def test_surrogate_is_combination_surrogate(self, bkd) -> None:
        """Test that result.surrogate is a CombinationSurrogate."""
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level=2)

        samples = fitter.get_samples()
        values = bkd.zeros((1, samples.shape[1]))
        result = fitter.fit(values)

        assert isinstance(result.surrogate, CombinationSurrogate)

    def test_indices_downward_closed(self, bkd) -> None:
        """Test that result indices are downward closed."""
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level=3)

        samples = fitter.get_samples()
        values = bkd.zeros((1, samples.shape[1]))
        result = fitter.fit(values)

        assert is_downward_closed(result.indices, bkd)


# =============================================================================
# Quadrature / moment tests
# =============================================================================


class TestFitterQuadrature:
    """Tests for mean/variance via IsotropicSparseGridFitter."""

    def _make_fitter(self, level, bkd):
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        return IsotropicSparseGridFitter(bkd, tp_factory, level)

    def _marginals(self, bkd):
        """The marginals _make_fitter builds its factories from."""
        return [UniformMarginal(-1.0, 1.0, bkd) for _ in range(2)]

    def test_mean_monomial_exact(self, bkd) -> None:
        """E[x^2 + y^2] = 2/3 on [-1,1]^2."""
        fitter = self._make_fitter(level=2, bkd=bkd)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]
        values = bkd.reshape(x**2 + y**2, (1, -1))
        result = fitter.fit(values)

        mean = QuadratureMoments(result.surrogate).mean()
        bkd.assert_allclose(mean, bkd.asarray([2.0 / 3.0]), rtol=1e-12)

    def test_mean_mixed_monomial(self, bkd) -> None:
        """E[x^2*y^2] = 1/9 on [-1,1]^2."""
        fitter = self._make_fitter(level=3, bkd=bkd)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]
        values = bkd.reshape(x**2 * y**2, (1, -1))
        result = fitter.fit(values)

        mean = QuadratureMoments(result.surrogate).mean()
        bkd.assert_allclose(mean, bkd.asarray([1.0 / 9.0]), rtol=1e-12)

    def test_integration_symmetry_odd_function(self, bkd) -> None:
        """Odd functions integrate to zero on symmetric domain."""
        fitter = self._make_fitter(level=3, bkd=bkd)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]

        values = bkd.reshape(x + y, (1, -1))
        result = fitter.fit(values)
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            bkd.asarray([0.0]),
            atol=1e-14,
        )

    def test_variance_sum_function(self, bkd) -> None:
        """Var[x + y] = 2/3 on [-1,1]^2."""
        fitter = self._make_fitter(level=2, bkd=bkd)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]
        values = bkd.reshape(x + y, (1, -1))
        result = fitter.fit(values)

        # The analytic variance of the target, so PCEMoments.
        variance = PCEMoments(
            result.surrogate, create_bases_1d(self._marginals(bkd), bkd)
        ).variance()
        bkd.assert_allclose(variance, bkd.asarray([2.0 / 3.0]), rtol=1e-10)

    def test_variance_product_function(self, bkd) -> None:
        """Var[x*y] = 1/9 on [-1,1]^2."""
        fitter = self._make_fitter(level=2, bkd=bkd)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]
        values = bkd.reshape(x * y, (1, -1))
        result = fitter.fit(values)

        # The analytic variance of the target, so PCEMoments.
        variance = PCEMoments(
            result.surrogate, create_bases_1d(self._marginals(bkd), bkd)
        ).variance()
        bkd.assert_allclose(variance, bkd.asarray([1.0 / 9.0]), rtol=1e-10)


# =============================================================================
# Parametrized exact interpolation tests
# =============================================================================


class TestFitterInterpolation:
    """Parametrized exact interpolation tests.

    For each basis type (Gauss, Leja, CC) and each dimension/marginal combo,
    creates a PCE that the sparse grid can exactly represent at the given
    level, then verifies interpolation is exact at random test points.
    """

    @pytest.mark.parametrize(
        "name,joint_config,level",
        GAUSS_INTERPOLATION_CONFIGS,
    )
    @slow_test
    def test_gauss_interpolation(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Gauss quadrature fitter exactly interpolates PCE."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, GaussLagrangeFactory)

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(surrogate(test_pts), pce(test_pts), rtol=1e-10)

    @pytest.mark.parametrize(
        "name,joint_config,level",
        LEJA_INTERPOLATION_CONFIGS,
    )
    def test_leja_interpolation(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Leja quadrature fitter exactly interpolates PCE."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, leja_constructor_for(joint_config))

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(surrogate(test_pts), pce(test_pts), rtol=1e-10)

    @pytest.mark.parametrize(
        "name,joint_config,level",
        CC_INTERPOLATION_CONFIGS,
    )
    @slower_test
    def test_cc_interpolation(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Clenshaw-Curtis fitter exactly interpolates PCE."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, ClenshawCurtisLagrangeFactory)

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(20)
        bkd.assert_allclose(surrogate(test_pts), pce(test_pts), rtol=1e-10)


# =============================================================================
# Parametrized exact integration tests
# =============================================================================


class TestFitterIntegration:
    """Parametrized integration (mean) tests.

    For Lagrange-type bases (Gauss, Leja, CC), the PCE mean equals its
    constant coefficient c_0. This verifies the sparse grid quadrature
    computes the exact mean.
    """

    @pytest.mark.parametrize(
        "name,joint_config,level",
        GAUSS_INTEGRATION_CONFIGS,
    )
    def test_gauss_integration_mean(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Gauss quadrature mean equals PCE constant coefficient."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, GaussLagrangeFactory)

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)

        expected_mean = pce.get_coefficients()[0, :]
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            expected_mean,
            rtol=1e-10,
        )

    @pytest.mark.parametrize(
        "name,joint_config,level",
        LEJA_INTEGRATION_CONFIGS,
    )
    def test_leja_integration_mean(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Leja quadrature mean equals PCE constant coefficient."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, leja_constructor_for(joint_config))

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)

        expected_mean = pce.get_coefficients()[0, :]
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            expected_mean,
            rtol=1e-10,
        )

    @pytest.mark.parametrize(
        "name,joint_config,level",
        CC_INTEGRATION_CONFIGS,
    )
    def test_cc_integration_mean(
        self, name: str, joint_config: str, level: int, bkd
    ) -> None:
        """Test Clenshaw-Curtis quadrature mean equals PCE constant coeff."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=1, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, ClenshawCurtisLagrangeFactory)

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)

        expected_mean = pce.get_coefficients()[0, :]
        bkd.assert_allclose(
            QuadratureMoments(result.surrogate).mean(),
            expected_mean,
            rtol=1e-10,
        )


# =============================================================================
# Multi-QoI tests
# =============================================================================


class TestFitterMultiQoI:
    """Multi-QoI interpolation tests using IsotropicSparseGridFitter."""

    @pytest.mark.parametrize(
        "name,joint_config,level,nqoi",
        MULTI_QOI_CONFIGS,
    )
    @slowest_test
    def test_multi_qoi_interpolation(
        self, name: str, joint_config: str, level: int, nqoi: int, bkd
    ) -> None:
        """Test multi-QoI fitter exactly interpolates PCE."""
        joint = create_test_joint(joint_config, bkd)
        pce = create_test_pce(joint, level, nqoi=nqoi, bkd=bkd)
        fitter = _create_fitter(joint, level, bkd, GaussLagrangeFactory)

        samples = fitter.get_samples()
        values = pce(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(10)
        sg_result = surrogate(test_pts)
        expected = pce(test_pts)

        assert sg_result.shape[0] == nqoi
        bkd.assert_allclose(sg_result, expected, rtol=1e-10)


# =============================================================================
# Piecewise interpolation tests (convergence, not exact)
# =============================================================================


class TestFitterPiecewiseInterpolation:
    """Piecewise interpolation tests: convergence on smooth functions."""

    @pytest.mark.parametrize(
        "name,joint_config,level,constructor,tol",
        PIECEWISE_INTERPOLATION_CONFIGS,
    )
    def test_piecewise_interpolation_error(
        self,
        name: str,
        joint_config: str,
        level: int,
        constructor: BasisFactoryConstructor,
        tol: float,
        bkd,
    ) -> None:
        """Test piecewise fitter achieves expected interpolation error."""
        joint = create_test_joint(joint_config, bkd)
        fitter = _create_fitter(joint, level, bkd, constructor)
        test_func = create_smooth_test_function(joint, bkd)

        samples = fitter.get_samples()
        values = test_func(samples)
        result = fitter.fit(values)
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(50)
        error = float(
            bkd.to_numpy(bkd.max(bkd.abs(surrogate(test_pts) - test_func(test_pts))))
        )
        assert error < tol

    @pytest.mark.parametrize(
        "name,constructor,expected_min_ratio",
        [
            ("linear_convergence", piecewise_linear_factory, 2.5),
            ("quadratic_convergence", piecewise_quadratic_factory, 5.0),
            ("cubic_convergence", piecewise_cubic_factory, 10.0),
        ],
    )
    @slower_test
    def test_piecewise_convergence_rate(
        self,
        name: str,
        constructor: BasisFactoryConstructor,
        expected_min_ratio: float,
        bkd,
    ) -> None:
        """Test piecewise convergence rates O(h^p)."""
        joint = create_test_joint("2d_uniform", bkd)
        test_func = create_smooth_test_function(joint, bkd)

        level1, level2 = 5, 6
        errors = []
        for level in [level1, level2]:
            fitter = _create_fitter(joint, level, bkd, constructor)
            samples = fitter.get_samples()
            result = fitter.fit(test_func(samples))
            surrogate = result.surrogate

            np.random.seed(123)
            test_pts = joint.rvs(200)
            error = float(
                bkd.to_numpy(
                    bkd.max(bkd.abs(surrogate(test_pts) - test_func(test_pts)))
                )
            )
            errors.append(error)

        ratio = errors[0] / errors[1]
        assert ratio > expected_min_ratio, (
            f"{name}: error ratio {ratio:.2f} < {expected_min_ratio}"
        )


# =============================================================================
# Mixed basis interpolation tests
# =============================================================================


class TestFitterMixedInterpolation:
    """Mixed Lagrange + piecewise interpolation tests."""

    @pytest.mark.parametrize(
        "name,joint_config,level,constructors",
        MIXED_BASIS_INTERPOLATION_CONFIGS,
    )
    @slow_test
    def test_mixed_interpolation_error(
        self,
        name: str,
        joint_config: str,
        level: int,
        constructors: List[BasisFactoryConstructor],
        bkd,
    ) -> None:
        """Test mixed basis fitter achieves small interpolation error."""
        joint = create_test_joint(joint_config, bkd)
        fitter = _create_fitter_mixed(joint, level, bkd, constructors)
        test_func = create_smooth_test_function(joint, bkd)

        samples = fitter.get_samples()
        result = fitter.fit(test_func(samples))
        surrogate = result.surrogate

        np.random.seed(123)
        test_pts = joint.rvs(50)
        error = float(
            bkd.to_numpy(bkd.max(bkd.abs(surrogate(test_pts) - test_func(test_pts))))
        )
        assert error < 1e-3


# =============================================================================
# Piecewise / mixed integration tests
# =============================================================================


class TestFitterPiecewiseIntegration:
    """Piecewise integration tests (mean against Gauss reference)."""

    @pytest.mark.parametrize(
        "name,joint_config,level,constructor",
        PIECEWISE_INTEGRATION_CONFIGS,
    )
    def test_piecewise_integration(
        self,
        name: str,
        joint_config: str,
        level: int,
        constructor: BasisFactoryConstructor,
        bkd,
    ) -> None:
        """Test piecewise quadrature mean against Gauss reference."""
        joint = create_test_joint(joint_config, bkd)
        fitter = _create_fitter(joint, level, bkd, constructor)
        test_func = create_smooth_test_function(joint, bkd)

        samples = fitter.get_samples()
        result = fitter.fit(test_func(samples))
        grid_mean = QuadratureMoments(result.surrogate).mean()

        ref_fitter = _create_fitter(joint, level + 2, bkd, GaussLagrangeFactory)
        ref_samples = ref_fitter.get_samples()
        ref_result = ref_fitter.fit(test_func(ref_samples))
        ref_mean = QuadratureMoments(ref_result.surrogate).mean()

        bkd.assert_allclose(grid_mean, ref_mean, atol=1e-10)

    @pytest.mark.parametrize(
        "name,joint_config,level,constructors",
        MIXED_BASIS_INTEGRATION_CONFIGS,
    )
    def test_mixed_integration(
        self,
        name: str,
        joint_config: str,
        level: int,
        constructors: List[BasisFactoryConstructor],
        bkd,
    ) -> None:
        """Test mixed basis quadrature mean against Gauss reference."""
        joint = create_test_joint(joint_config, bkd)
        fitter = _create_fitter_mixed(joint, level, bkd, constructors)
        test_func = create_smooth_test_function(joint, bkd)

        samples = fitter.get_samples()
        result = fitter.fit(test_func(samples))
        grid_mean = QuadratureMoments(result.surrogate).mean()

        ref_fitter = _create_fitter(joint, level + 2, bkd, GaussLagrangeFactory)
        ref_samples = ref_fitter.get_samples()
        ref_result = ref_fitter.fit(test_func(ref_samples))
        ref_mean = QuadratureMoments(ref_result.surrogate).mean()

        bkd.assert_allclose(grid_mean, ref_mean, atol=1e-10)


# =============================================================================
# Legacy comparison tests
# =============================================================================


# =============================================================================
# DerivativeChecker tests on CombinationSurrogate
# =============================================================================


class TestFitterDerivatives:
    """DerivativeChecker tests on CombinationSurrogate from fitter."""

    def _make_surrogate(self, func_name, bkd):
        """Create a fitted surrogate for a polynomial test function."""
        marginal = UniformMarginal(-1.0, 1.0, bkd)
        factories = [GaussLagrangeFactory(marginal, bkd)] * 2
        growth = LinearGrowthRule(scale=1, shift=1)
        tp_factory = TensorProductSubspaceFactory(bkd, factories, growth)
        fitter = IsotropicSparseGridFitter(bkd, tp_factory, level=3)
        samples = fitter.get_samples()
        x, y = samples[0, :], samples[1, :]

        if func_name == "quadratic":
            values = bkd.reshape(x**2 + y**2, (1, -1))
        elif func_name == "cubic":
            values = bkd.reshape(x**3 + x * y**2, (1, -1))
        else:
            raise ValueError(func_name)
        return fitter.fit(values).surrogate

    def test_jacobian_quadratic(self, bkd) -> None:
        """Test jacobian of interpolated x^2 + y^2."""
        surrogate = self._make_surrogate("quadratic", bkd)
        sample = bkd.asarray([[0.3], [0.5]])
        jac = surrogate.derivatives().jacobian(sample)
        expected_jac = bkd.asarray([[0.6, 1.0]])
        bkd.assert_allclose(jac, expected_jac, rtol=1e-10)

    def test_hvp_quadratic(self, bkd) -> None:
        """Test HVP of interpolated x^2 + y^2."""
        surrogate = self._make_surrogate("quadratic", bkd)
        sample = bkd.asarray([[0.3], [0.5]])
        vec = bkd.asarray([[1.0], [0.0]])
        hvp = surrogate.derivatives().hvp(sample, vec)
        expected_hvp = bkd.asarray([[2.0], [0.0]])
        bkd.assert_allclose(hvp, expected_hvp, atol=1e-12)

    @pytest.mark.slow_on("TorchBkd")
    def test_derivative_checker(self, bkd) -> None:
        """Test DerivativeChecker passes for jacobian and HVP."""
        from pyapprox.functions.derivative_checks.derivative_checker import (
            DerivativeChecker,
        )

        surrogate = self._make_surrogate("cubic", bkd)
        sample = bkd.asarray([[0.3], [0.5]])
        checker = DerivativeChecker(surrogate)
        errors = checker.check_derivatives(sample)
        # errors[0] is jacobian FD errors, errors[1] is HVP FD errors
        for err in errors:
            ratio = float(bkd.to_numpy(checker.error_ratio(err)))
            assert ratio < 1e-6
