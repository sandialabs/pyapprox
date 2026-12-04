import numpy as np
import pytest

from pyapprox.quadrature.measures import UniformUnitCube
from pyapprox.quadrature.pushforward import ReferenceSequenceProtocol
from pyapprox.quadrature.sampling.latin_hypercube import LatinHypercubeSampler
from pyapprox.util.backends.protocols import Array, Backend


def _assert_latin_hypercube(bkd: Backend[Array], samples: Array) -> None:
    """Assert each 1D projection has exactly one point per stratum."""
    nvars, nsamples = samples.shape
    # guard against points exactly at 1.0
    strata = bkd.clip(bkd.floor(samples * nsamples), 0, nsamples - 1)
    expected = bkd.asarray([float(kk) for kk in range(nsamples)])
    for dd in range(nvars):
        bkd.assert_allclose(bkd.sort(strata[dd]), expected, rtol=0.0)


class TestLatinHypercubeSampler:
    def test_shapes_and_weights(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 3, 10
        sampler = LatinHypercubeSampler(nvars, bkd, seed=42)
        assert sampler.nvars() == nvars
        assert sampler.bkd() is bkd
        samples, weights = sampler.sample(nsamples)
        assert samples.shape == (nvars, nsamples)
        assert weights.shape == (nsamples,)
        bkd.assert_allclose(bkd.full((nsamples,), 1.0 / nsamples), weights)

    def test_reference_measure_is_unit_cube(self, bkd: Backend[Array]) -> None:
        sampler = LatinHypercubeSampler(3, bkd, seed=0)
        assert isinstance(sampler, ReferenceSequenceProtocol)
        assert sampler.reference_measure() == UniformUnitCube(3)

    def test_latin_hypercube_property(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 4, 20
        sampler = LatinHypercubeSampler(nvars, bkd, seed=0)
        samples, _ = sampler.sample(nsamples)
        assert bkd.to_bool(bkd.all(samples >= 0.0))
        assert bkd.to_bool(bkd.all(samples <= 1.0))
        _assert_latin_hypercube(bkd, samples)

    def test_centered_when_not_scrambled(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 2, 8
        sampler = LatinHypercubeSampler(nvars, bkd, scramble=False, seed=0)
        samples, _ = sampler.sample(nsamples)
        _assert_latin_hypercube(bkd, samples)
        # points must sit at stratum midpoints (k + 0.5) / nsamples
        midpoints = (bkd.floor(samples * nsamples) + 0.5) / nsamples
        bkd.assert_allclose(samples, midpoints)

    def test_single_shot_raises_and_reset_reproduces(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 3, 10
        sampler = LatinHypercubeSampler(nvars, bkd, seed=42)
        samples1, _ = sampler.sample(nsamples)
        with pytest.raises(RuntimeError, match="not extensible"):
            sampler.sample(nsamples)
        sampler.reset()
        samples2, _ = sampler.sample(nsamples)
        # same seed and nsamples -> same design after reset
        bkd.assert_allclose(samples1, samples2)

    def test_seed_reproducibility(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 3, 10
        samples1, _ = LatinHypercubeSampler(nvars, bkd, seed=7).sample(nsamples)
        samples2, _ = LatinHypercubeSampler(nvars, bkd, seed=7).sample(nsamples)
        samples3, _ = LatinHypercubeSampler(nvars, bkd, seed=8).sample(nsamples)
        bkd.assert_allclose(samples1, samples2)
        assert not np.allclose(bkd.to_numpy(samples1), bkd.to_numpy(samples3))

    def test_strength_two(self, bkd: Backend[Array]) -> None:
        # strength=2 requires nsamples = p**2 (p prime) and nvars <= p + 1
        nvars, nsamples = 3, 25
        sampler = LatinHypercubeSampler(nvars, bkd, strength=2, seed=0)
        samples, _ = sampler.sample(nsamples)
        _assert_latin_hypercube(bkd, samples)

    def test_optimization_random_cd(self, bkd: Backend[Array]) -> None:
        nvars, nsamples = 2, 10
        sampler = LatinHypercubeSampler(nvars, bkd, optimization="random-cd", seed=0)
        samples, _ = sampler.sample(nsamples)
        _assert_latin_hypercube(bkd, samples)

    def test_integration_accuracy(self, bkd: Backend[Array]) -> None:
        # LHS variance for sum of 1D functions is much lower than MC:
        # integrate f(x) = sum_d x_d**2 over [0, 1]^d, exact = d / 3
        nvars, nsamples = 4, 100
        sampler = LatinHypercubeSampler(nvars, bkd, seed=3)
        samples, weights = sampler.sample(nsamples)
        estimate = bkd.sum(bkd.sum(samples**2, axis=0) * weights)
        bkd.assert_allclose(
            bkd.reshape(estimate, (1,)), bkd.asarray([nvars / 3.0]), atol=1e-2
        )
