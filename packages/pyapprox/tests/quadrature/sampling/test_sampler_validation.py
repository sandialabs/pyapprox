"""Every sampler is a reference sequence on the unit cube.

The samplers return points on [0, 1]^d with equal weights; a distribution
is reached by composing them with a transform in a CubatureSequence.
"""

from typing import Type, Union

import pytest

from pyapprox.quadrature.measures import UniformUnitCube
from pyapprox.quadrature.pushforward import ReferenceSequenceProtocol
from pyapprox.quadrature.sampling import (
    HaltonSampler,
    LatinHypercubeSampler,
    SobolSampler,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.protocols.sampling import QuadratureSamplerProtocol

SamplerClass = Union[
    Type[HaltonSampler[Array]],
    Type[LatinHypercubeSampler[Array]],
    Type[SobolSampler[Array]],
]
SAMPLER_CLASSES = [HaltonSampler, LatinHypercubeSampler, SobolSampler]


class TestSamplersAreReferenceSequences:
    @pytest.mark.parametrize("sampler_cls", SAMPLER_CLASSES)
    def test_satisfies_protocols(
        self, bkd: Backend[Array], sampler_cls: SamplerClass[Array]
    ) -> None:
        sampler = sampler_cls(3, bkd, seed=0)
        assert isinstance(sampler, ReferenceSequenceProtocol)
        assert isinstance(sampler, QuadratureSamplerProtocol)
        assert sampler.reference_measure() == UniformUnitCube(3)

    @pytest.mark.parametrize("sampler_cls", SAMPLER_CLASSES)
    def test_points_on_unit_cube_with_equal_weights(
        self, bkd: Backend[Array], sampler_cls: SamplerClass[Array]
    ) -> None:
        nvars, nsamples = 2, 8
        samples, weights = sampler_cls(nvars, bkd, seed=0).sample(nsamples)
        assert samples.shape == (nvars, nsamples)
        assert bkd.to_bool(bkd.all(samples >= 0.0))
        assert bkd.to_bool(bkd.all(samples <= 1.0))
        bkd.assert_allclose(weights, bkd.full((nsamples,), 1.0 / nsamples))

    @pytest.mark.parametrize("sampler_cls", SAMPLER_CLASSES)
    def test_rejects_removed_distribution_argument(
        self, bkd: Backend[Array], sampler_cls: SamplerClass[Array]
    ) -> None:
        with pytest.raises(TypeError, match="distribution"):
            sampler_cls(2, bkd, distribution=None)  # type: ignore[call-arg]
