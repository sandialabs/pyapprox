"""
Tests for quadrature samplers.

Tests cover:
- Sample shape correctness
- Weight normalization
- Reproducibility with seeds/reset
- Halton sequence properties
- Gaussian quadrature accuracy
- OED sampler joint/prior sampling
"""

from __future__ import annotations

from typing import Optional, Tuple

# TODO: should we split up into smaller tests files.
import numpy as np
import pytest

from pyapprox.expdesign.data.generator import OEDDataGenerator
from pyapprox.expdesign.quadrature import (
    GaussianQuadratureSampler,
    HaltonSampler,
    MonteCarloSampler,
    OEDQuadratureSampler,
    SobolSampler,
)
from pyapprox.expdesign.quadrature.strategies import (
    GaussStrategy,
    HaltonStrategy,
    SobolStrategy,
)
from pyapprox.probability.joint import IndependentJoint
from pyapprox.probability.transforms.inverse_cdf import InverseCDFTransform
from pyapprox.probability.univariate import (
    GaussianMarginal,
    UniformMarginal,
)
from pyapprox.quadrature.measures import UniformUnitCube
from pyapprox.quadrature.pushforward import CubatureSequence
from pyapprox.util.backends.protocols import Array, Backend


def _standard_normal(bkd: Backend[Array], nvars: int) -> IndependentJoint[Array]:
    marginals = [GaussianMarginal(0.0, 1.0, bkd) for _ in range(nvars)]
    return IndependentJoint(marginals, bkd)


class TestMonteCarloSampler:
    """Base test class for Monte Carlo sampler."""

    def _create_gaussian_distribution(
        self,
        bkd: Backend[Array],
        nvars: int = 3,
    ) -> IndependentJoint[Array]:
        """Create a standard normal joint distribution."""
        marginals = [GaussianMarginal(0.0, 1.0, bkd) for _ in range(nvars)]
        return IndependentJoint(marginals, bkd)

    def _create_uniform_distribution(
        self,
        bkd: Backend[Array],
        nvars: int = 3,
    ) -> IndependentJoint[Array]:
        """Create a uniform [0, 1] joint distribution."""
        marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(nvars)]
        return IndependentJoint(marginals, bkd)

    def test_weights_sum_to_one(self, bkd: Backend[Array]) -> None:
        """Test that weights sum to 1."""
        distribution = self._create_gaussian_distribution(bkd)
        sampler = MonteCarloSampler(distribution, bkd)
        _, weights = sampler.sample(100)

        weight_sum = bkd.sum(weights)
        expected = bkd.asarray(1.0)
        bkd.assert_allclose(weight_sum, expected, rtol=1e-10)

    def test_uniform_weights(self, bkd: Backend[Array]) -> None:
        """Test that all weights are equal."""
        distribution = self._create_gaussian_distribution(bkd)
        sampler = MonteCarloSampler(distribution, bkd)
        nsamples = 50
        _, weights = sampler.sample(nsamples)

        expected_weight = bkd.asarray(1.0 / nsamples)
        bkd.assert_allclose(weights[0], expected_weight, rtol=1e-10)
        bkd.assert_allclose(weights[-1], expected_weight, rtol=1e-10)

    def test_uniform_samples_in_range(self, bkd: Backend[Array]) -> None:
        """Test uniform distribution samples are in [0, 1]."""
        distribution = self._create_uniform_distribution(bkd)
        sampler = MonteCarloSampler(distribution, bkd)
        samples, _ = sampler.sample(1000)

        samples_np = bkd.to_numpy(samples)
        assert np.all(samples_np >= 0.0)
        assert np.all(samples_np <= 1.0)


class TestHaltonSampler:
    """Base test class for Halton sampler."""

    def test_weights_sum_to_one(self, bkd: Backend[Array]) -> None:
        """Test that weights sum to 1."""
        sampler = HaltonSampler(3, bkd, seed=42)
        _, weights = sampler.sample(100)

        weight_sum = bkd.sum(weights)
        expected = bkd.asarray(1.0)
        bkd.assert_allclose(weight_sum, expected, rtol=1e-10)

    def test_deterministic_with_seed(self, bkd: Backend[Array]) -> None:
        """Test that same seed gives same samples."""
        sampler1 = HaltonSampler(3, bkd, seed=42)
        sampler2 = HaltonSampler(3, bkd, seed=42)

        samples1, _ = sampler1.sample(50)
        samples2, _ = sampler2.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_deterministic_without_scramble(self, bkd: Backend[Array]) -> None:
        """Test that unscrambled Halton is deterministic."""
        sampler1 = HaltonSampler(3, bkd, start_index=0, scramble=False)
        sampler2 = HaltonSampler(3, bkd, start_index=0, scramble=False)

        samples1, _ = sampler1.sample(50)
        samples2, _ = sampler2.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_reset_restarts_sequence(self, bkd: Backend[Array]) -> None:
        """Test that reset restarts the sequence."""
        sampler = HaltonSampler(3, bkd, start_index=0, seed=42)

        samples1, _ = sampler.sample(50)
        sampler.reset()
        samples2, _ = sampler.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_sequential_samples_different(self, bkd: Backend[Array]) -> None:
        """Test that sequential batches give different samples."""
        sampler = HaltonSampler(3, bkd, start_index=0, seed=42)

        samples1, _ = sampler.sample(50)
        samples2, _ = sampler.sample(50)

        # The two batches should be different (continuing sequence)
        samples1_np = bkd.to_numpy(samples1)
        samples2_np = bkd.to_numpy(samples2)
        assert not np.allclose(samples1_np, samples2_np)

    def test_uniform_samples_without_transform(self, bkd: Backend[Array]) -> None:
        """Test uniform samples are in [0, 1] when not transforming."""
        sampler = HaltonSampler(3, bkd, start_index=1, seed=42)
        samples, _ = sampler.sample(100)

        samples_np = bkd.to_numpy(samples)
        assert np.all(samples_np >= 0.0)
        assert np.all(samples_np <= 1.0)

    def test_normal_transform(self, bkd: Backend[Array]) -> None:
        """Test that transformed samples have approximately normal stats."""
        sampler = CubatureSequence(
            HaltonSampler(3, bkd, start_index=1, seed=42),
            InverseCDFTransform(_standard_normal(bkd, 3)),
        )
        samples, _ = sampler.sample(1000)

        samples_np = bkd.to_numpy(samples)
        # Check mean is close to 0
        assert np.abs(np.mean(samples_np)) < 0.1
        # Check std is close to 1
        assert np.abs(np.std(samples_np) - 1.0) < 0.1

    def test_start_index_skips_samples(self, bkd: Backend[Array]) -> None:
        """Test that start_index skips the initial samples."""
        # Get samples starting from 0
        sampler1 = HaltonSampler(3, bkd, start_index=0, scramble=False)
        samples_full, _ = sampler1.sample(10)

        # Get samples starting from 2
        sampler2 = HaltonSampler(3, bkd, start_index=2, scramble=False)
        samples_skip, _ = sampler2.sample(8)

        # Samples starting from 2 should match samples[2:] from full
        bkd.assert_allclose(samples_full[:, 2:], samples_skip, rtol=1e-12)


class TestSobolSampler:
    """Base test class for Sobol sampler."""

    def test_weights_sum_to_one(self, bkd: Backend[Array]) -> None:
        """Test that weights sum to 1."""
        sampler = SobolSampler(3, bkd, seed=42)
        _, weights = sampler.sample(100)

        weight_sum = bkd.sum(weights)
        expected = bkd.asarray(1.0)
        bkd.assert_allclose(weight_sum, expected, rtol=1e-10)

    def test_deterministic_with_seed(self, bkd: Backend[Array]) -> None:
        """Test that same seed gives same samples."""
        sampler1 = SobolSampler(3, bkd, seed=42)
        sampler2 = SobolSampler(3, bkd, seed=42)

        samples1, _ = sampler1.sample(50)
        samples2, _ = sampler2.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_deterministic_without_scramble(self, bkd: Backend[Array]) -> None:
        """Test that unscrambled Sobol is deterministic."""
        sampler1 = SobolSampler(3, bkd, start_index=0, scramble=False)
        sampler2 = SobolSampler(3, bkd, start_index=0, scramble=False)

        samples1, _ = sampler1.sample(50)
        samples2, _ = sampler2.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_reset_restarts_sequence(self, bkd: Backend[Array]) -> None:
        """Test that reset restarts the sequence."""
        sampler = SobolSampler(3, bkd, start_index=0, seed=42)

        samples1, _ = sampler.sample(50)
        sampler.reset()
        samples2, _ = sampler.sample(50)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_sequential_samples_different(self, bkd: Backend[Array]) -> None:
        """Test that sequential batches give different samples."""
        sampler = SobolSampler(3, bkd, start_index=0, seed=42)

        samples1, _ = sampler.sample(50)
        samples2, _ = sampler.sample(50)

        # The two batches should be different (continuing sequence)
        samples1_np = bkd.to_numpy(samples1)
        samples2_np = bkd.to_numpy(samples2)
        assert not np.allclose(samples1_np, samples2_np)

    def test_uniform_samples_without_transform(self, bkd: Backend[Array]) -> None:
        """Test uniform samples are in [0, 1] when not transforming."""
        sampler = SobolSampler(3, bkd, start_index=1, seed=42)
        samples, _ = sampler.sample(100)

        samples_np = bkd.to_numpy(samples)
        assert np.all(samples_np >= 0.0)
        assert np.all(samples_np <= 1.0)

    def test_normal_transform(self, bkd: Backend[Array]) -> None:
        """Test that transformed samples have approximately normal stats."""
        sampler = CubatureSequence(
            SobolSampler(3, bkd, start_index=1, seed=42),
            InverseCDFTransform(_standard_normal(bkd, 3)),
        )
        samples, _ = sampler.sample(1000)

        samples_np = bkd.to_numpy(samples)
        # Check mean is close to 0
        assert np.abs(np.mean(samples_np)) < 0.1
        # Check std is close to 1
        assert np.abs(np.std(samples_np) - 1.0) < 0.1

    def test_start_index_skips_samples(self, bkd: Backend[Array]) -> None:
        """Test that start_index skips the initial samples."""
        # Get samples starting from 0
        sampler1 = SobolSampler(3, bkd, start_index=0, scramble=False)
        samples_full, _ = sampler1.sample(10)

        # Get samples starting from 2
        sampler2 = SobolSampler(3, bkd, start_index=2, scramble=False)
        samples_skip, _ = sampler2.sample(8)

        # Samples starting from 2 should match samples[2:] from full
        bkd.assert_allclose(samples_full[:, 2:], samples_skip, rtol=1e-12)

    def test_sobol_known_values(self, bkd: Backend[Array]) -> None:
        """Test Sobol sequence against known values."""
        # First few Sobol points in 2D (unscrambled)
        sampler = SobolSampler(2, bkd, start_index=0, scramble=False)
        samples, _ = sampler.sample(4)
        bkd.to_numpy(samples)

        # Known Sobol sequence values (first 4 points in 2D)
        # [0, 0], [0.5, 0.5], [0.75, 0.25], [0.25, 0.75]
        expected = bkd.asarray(
            [
                [0.0, 0.5, 0.75, 0.25],
                [0.0, 0.5, 0.25, 0.75],
            ]
        )
        bkd.assert_allclose(samples, expected, rtol=1e-10)


class TestGaussianQuadratureSampler:
    """Base test class for Gaussian quadrature sampler."""

    def test_npoints_method(self, bkd: Backend[Array]) -> None:
        """Test npoints() returns correct value."""
        nvars = 3
        npoints_1d = 4
        sampler = GaussianQuadratureSampler(nvars, bkd, npoints_1d)

        assert sampler.npoints() == npoints_1d**nvars

    def test_weights_positive(self, bkd: Backend[Array]) -> None:
        """Test that all weights are positive."""
        sampler = GaussianQuadratureSampler(2, bkd, 5)
        _, weights = sampler.sample(0)

        weights_np = bkd.to_numpy(weights)
        assert np.all(weights_np > 0)

    def test_weights_sum_approximately_one(self, bkd: Backend[Array]) -> None:
        """Test weights sum to approximately 1 (depends on normalization)."""
        sampler = GaussianQuadratureSampler(2, bkd, 5)
        _, weights = sampler.sample(0)

        # For probabilist's Hermite, weights should sum to 1
        weight_sum = bkd.sum(weights)
        expected = bkd.asarray(1.0)
        bkd.assert_allclose(weight_sum, expected, rtol=1e-6)

    def test_deterministic(self, bkd: Backend[Array]) -> None:
        """Test that quadrature is deterministic."""
        sampler1 = GaussianQuadratureSampler(2, bkd, 5)
        sampler2 = GaussianQuadratureSampler(2, bkd, 5)

        samples1, weights1 = sampler1.sample(0)
        samples2, weights2 = sampler2.sample(0)

        bkd.assert_allclose(samples1, samples2, rtol=1e-12)
        bkd.assert_allclose(weights1, weights2, rtol=1e-12)

    def test_integrates_polynomial_exactly(self, bkd: Backend[Array]) -> None:
        """Test that Gauss quadrature integrates polynomials exactly."""
        # Gauss-Hermite with n points integrates polynomials up to degree 2n-1
        nvars = 1
        npoints = 5  # Can integrate up to degree 9
        sampler = GaussianQuadratureSampler(nvars, bkd, npoints)
        samples, weights = sampler.sample(0)

        # Integrate x^2 * exp(-x^2/2) / sqrt(2*pi)
        # Expected value of X^2 for standard normal is 1
        x_squared = samples[0, :] ** 2
        integral = bkd.sum(weights * x_squared)

        expected = bkd.asarray(1.0)
        bkd.assert_allclose(integral, expected, rtol=1e-10)

    def test_integrates_multivariate_polynomial(self, bkd: Backend[Array]) -> None:
        """Test integration of multivariate polynomial."""
        nvars = 2
        npoints = 5
        sampler = GaussianQuadratureSampler(nvars, bkd, npoints)
        samples, weights = sampler.sample(0)

        # Integrate (x1^2 + x2^2) over standard 2D normal
        # E[X1^2 + X2^2] = 1 + 1 = 2
        x1_sq = samples[0, :] ** 2
        x2_sq = samples[1, :] ** 2
        integrand = x1_sq + x2_sq
        integral = bkd.sum(weights * integrand)

        expected = bkd.asarray(2.0)
        bkd.assert_allclose(integral, expected, rtol=1e-10)


class TestOEDQuadratureSampler:
    """Tests for OED quadrature sampler with single joint sampler."""

    def _joint_sampler(
        self, ndim: int, bkd: Backend[Array]
    ) -> CubatureSequence[Array, UniformUnitCube]:
        """Scrambled Halton points mapped to independent standard normals."""
        return CubatureSequence(
            HaltonSampler(ndim, bkd, seed=42),
            InverseCDFTransform(_standard_normal(bkd, ndim)),
        )

    def test_nvars_prior_method(self, bkd: Backend[Array]) -> None:
        """Test nvars_prior() returns correct value."""
        nvars_prior = 3
        nobs = 5
        ndim = nvars_prior + nobs
        joint_sampler = self._joint_sampler(ndim, bkd)
        oed_sampler = OEDQuadratureSampler(joint_sampler, nvars_prior, bkd)

        assert oed_sampler.nvars_prior() == nvars_prior
        assert oed_sampler.nobs() == nobs

    def test_reset(self, bkd: Backend[Array]) -> None:
        """Test that reset gives reproducible results with QMC samplers."""
        nvars_prior = 3
        nobs = 5
        ndim = nvars_prior + nobs
        joint_sampler = self._joint_sampler(ndim, bkd)
        oed_sampler = OEDQuadratureSampler(joint_sampler, nvars_prior, bkd)

        prior1, latent1, _ = oed_sampler.sample_joint(50)
        oed_sampler.reset()
        prior2, latent2, _ = oed_sampler.sample_joint(50)

        bkd.assert_allclose(prior1, prior2, rtol=1e-12)
        bkd.assert_allclose(latent1, latent2, rtol=1e-12)

    def test_sample_joint_shapes(self, bkd: Backend[Array]) -> None:
        """Test sample_joint returns correct shapes."""
        nvars_prior = 3
        nobs = 5
        nsamples = 100
        ndim = nvars_prior + nobs
        joint_sampler = self._joint_sampler(ndim, bkd)
        oed_sampler = OEDQuadratureSampler(joint_sampler, nvars_prior, bkd)

        prior_samples, latent_samples, weights = oed_sampler.sample_joint(nsamples)

        assert prior_samples.shape == (nvars_prior, nsamples)
        assert latent_samples.shape == (nobs, nsamples)
        assert weights.shape == (nsamples,)

    def test_sample_prior_shapes(self, bkd: Backend[Array]) -> None:
        """Test sample_prior returns correct shapes."""
        nvars_prior = 3
        nobs = 5
        nsamples = 100
        ndim = nvars_prior + nobs
        joint_sampler = self._joint_sampler(ndim, bkd)
        oed_sampler = OEDQuadratureSampler(joint_sampler, nvars_prior, bkd)

        prior_samples, weights = oed_sampler.sample_prior(nsamples)

        assert prior_samples.shape == (nvars_prior, nsamples)
        assert weights.shape == (nsamples,)

    def test_invalid_nparams_raises(self, bkd: Backend[Array]) -> None:
        """Test that nparams >= joint_sampler.nvars() raises."""
        joint_sampler = HaltonSampler(5, bkd, seed=42)
        with pytest.raises(ValueError):
            OEDQuadratureSampler(joint_sampler, 5, bkd)

    def test_from_problem(self, bkd: Backend[Array]) -> None:
        """Test from_problem classmethod with distribution-based factory."""
        from pyapprox_benchmarks.problems.inverse import (
            build_linear_gaussian_inference_problem,
        )

        problem = build_linear_gaussian_inference_problem(
            nobs=5, degree=2, noise_std=1.0, prior_std=1.0, bkd=bkd
        )
        oed_sampler = OEDQuadratureSampler.from_problem(
            problem,
            lambda dist, b: CubatureSequence(
                HaltonSampler(dist.nvars(), b, seed=42), InverseCDFTransform(dist)
            ),
            bkd,
        )

        assert oed_sampler.nvars_prior() == problem.nparams()
        assert oed_sampler.nobs() == problem.nobs()

        prior, latent, weights = oed_sampler.sample_joint(50)
        assert prior.shape == (problem.nparams(), 50)
        assert latent.shape == (problem.nobs(), 50)


class _MidpointStrategy:
    """A user-defined strategy: every variable at its median, weight 1."""

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        probs = bkd.full((distribution.nvars(), 1), 0.5)
        return distribution.invcdf(probs), bkd.ones((1,))


class TestQuadratureStrategies:
    """Strategies are injected objects; any SamplerStrategy is accepted."""

    def test_halton_strategy_matches_sequence(self, bkd: Backend[Array]) -> None:
        """HaltonStrategy gives scrambled Halton mapped by the inverse CDF."""
        dist = _standard_normal(bkd, 2)
        strategy: HaltonStrategy[Array] = HaltonStrategy()
        samples_s, weights_s = strategy.sample(dist, 100, bkd, seed=42)
        sequence = CubatureSequence(
            HaltonSampler(2, bkd, seed=42), InverseCDFTransform(dist)
        )
        samples_d, weights_d = sequence.sample(100)
        bkd.assert_allclose(samples_s, samples_d, rtol=0.0)
        bkd.assert_allclose(weights_s, weights_d, rtol=0.0)

    def test_sobol_strategy_matches_sequence(self, bkd: Backend[Array]) -> None:
        """SobolStrategy gives scrambled Sobol mapped by the inverse CDF."""
        dist = _standard_normal(bkd, 2)
        strategy: SobolStrategy[Array] = SobolStrategy()
        samples_s, weights_s = strategy.sample(dist, 64, bkd, seed=42)
        sequence = CubatureSequence(
            SobolSampler(2, bkd, seed=42), InverseCDFTransform(dist)
        )
        samples_d, weights_d = sequence.sample(64)
        bkd.assert_allclose(samples_s, samples_d, rtol=0.0)
        bkd.assert_allclose(weights_s, weights_d, rtol=0.0)

    def test_gauss_strategy_moments(self, bkd: Backend[Array]) -> None:
        """Gauss-Hermite on N(1, 2^2) x N(-1, 0.5^2) is exact for quadratics."""
        dist = IndependentJoint(
            [GaussianMarginal(1.0, 2.0, bkd), GaussianMarginal(-1.0, 0.5, bkd)], bkd
        )
        strategy: GaussStrategy[Array] = GaussStrategy()
        samples, weights = strategy.sample(dist, 16, bkd)
        mean = bkd.sum(weights * samples, axis=1)
        second = bkd.sum(weights * samples**2, axis=1)
        bkd.assert_allclose(mean, bkd.asarray([1.0, -1.0]), atol=1e-14)
        bkd.assert_allclose(second, bkd.asarray([5.0, 1.25]), rtol=1e-14)

    def test_gauss_strategy_rejects_non_gaussian(self, bkd: Backend[Array]) -> None:
        dist = IndependentJoint([UniformMarginal(0.0, 1.0, bkd)], bkd)
        strategy: GaussStrategy[Array] = GaussStrategy()
        with pytest.raises(TypeError, match="GaussianMarginal"):
            strategy.sample(dist, 4, bkd)

    def test_generator_accepts_user_strategy(self, bkd: Backend[Array]) -> None:
        """A strategy defined outside the library needs no registration."""
        dist = IndependentJoint(
            [GaussianMarginal(3.0, 1.0, bkd), UniformMarginal(0.0, 4.0, bkd)], bkd
        )
        samples, weights = OEDDataGenerator(bkd).setup_quadrature_data(
            _MidpointStrategy(), dist, 1, "inner"
        )
        bkd.assert_allclose(samples, bkd.asarray([[3.0], [2.0]]))
        bkd.assert_allclose(weights, bkd.ones((1,)))

    def test_generator_rejects_non_strategy(self, bkd: Backend[Array]) -> None:
        dist = _standard_normal(bkd, 2)
        with pytest.raises(TypeError, match="SamplerStrategy"):
            OEDDataGenerator(bkd).setup_quadrature_data(
                "MC",  # type: ignore[arg-type]
                dist,
                4,
                "inner",
            )
