"""Quasi-Monte Carlo points mapped to a joint by its inverse CDF.

A sequence on [0, 1]^d composed with :class:`InverseCDFTransform` gives the
points the samplers' ``distribution=`` argument gives, and the standard
normal ``transform_to_normal=True`` points wherever those were not
clipped.
"""

import pytest

from pyapprox.probability.joint.independent import IndependentJoint
from pyapprox.probability.transforms.inverse_cdf import InverseCDFTransform
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.quadrature.measures import UniformSymmetricCube, UniformUnitCube
from pyapprox.quadrature.pushforward import CubatureSequence
from pyapprox.quadrature.sampling.halton import HaltonSampler
from pyapprox.quadrature.sampling.latin_hypercube import LatinHypercubeSampler
from pyapprox.quadrature.sampling.sobol import SobolSampler
from pyapprox.util.backends.protocols import Array, Backend


def _joint(bkd: Backend[Array]) -> IndependentJoint[Array]:
    return IndependentJoint(
        [UniformMarginal(-1.0, 3.0, bkd), GaussianMarginal(0.5, 2.0, bkd)], bkd
    )


def _standard_normal(bkd: Backend[Array], nvars: int) -> IndependentJoint[Array]:
    return IndependentJoint([GaussianMarginal(0.0, 1.0, bkd)] * nvars, bkd)


class TestInverseCDFTransform:
    def test_halton_matches_distribution_argument(self, bkd: Backend[Array]) -> None:
        joint = _joint(bkd)
        old = HaltonSampler(2, bkd, distribution=joint, seed=3)
        new = CubatureSequence(
            HaltonSampler(2, bkd, seed=3), InverseCDFTransform(joint)
        )
        for nsamples in (16, 9):
            old_samples, old_weights = old.sample(nsamples)
            new_samples, new_weights = new.sample(nsamples)
            bkd.assert_allclose(new_samples, old_samples, rtol=0.0)
            bkd.assert_allclose(new_weights, old_weights, rtol=0.0)

    def test_latin_hypercube_matches_distribution_argument(
        self, bkd: Backend[Array]
    ) -> None:
        joint = _joint(bkd)
        old_samples, _ = LatinHypercubeSampler(
            2, bkd, distribution=joint, seed=5
        ).sample(12)
        new_samples, _ = CubatureSequence(
            LatinHypercubeSampler(2, bkd, seed=5), InverseCDFTransform(joint)
        ).sample(12)
        bkd.assert_allclose(new_samples, old_samples, rtol=0.0)

    def test_sobol_matches_transform_to_normal(self, bkd: Backend[Array]) -> None:
        # Unscrambled from index 1, no point is within 1e-10 of 0 or 1, so
        # the old path's clipping changes nothing.
        old_samples, _ = SobolSampler(
            3, bkd, start_index=1, scramble=False, transform_to_normal=True
        ).sample(32)
        new_samples, _ = CubatureSequence(
            SobolSampler(3, bkd, start_index=1, scramble=False),
            InverseCDFTransform(_standard_normal(bkd, 3)),
        ).sample(32)
        bkd.assert_allclose(new_samples, old_samples, rtol=1e-15, atol=1e-15)

    def test_point_at_zero_maps_to_minus_infinity(self, bkd: Backend[Array]) -> None:
        # Unscrambled Sobol starts at the origin; nothing is clipped.
        samples, _ = CubatureSequence(
            SobolSampler(2, bkd, scramble=False),
            InverseCDFTransform(_standard_normal(bkd, 2)),
        ).sample(1)
        bkd.assert_allclose(samples, bkd.full((2, 1), -float("inf")))

    def test_measure_is_pushforward_of_unit_cube(self, bkd: Backend[Array]) -> None:
        transform = InverseCDFTransform(_joint(bkd))
        measure = CubatureSequence(HaltonSampler(2, bkd), transform).measure()
        assert measure.reference == UniformUnitCube(2)
        assert measure.transform is transform

    def test_rejects_non_joint(self) -> None:
        with pytest.raises(TypeError, match="JointInvCDFProtocol"):
            InverseCDFTransform(object())  # type: ignore[arg-type]

    def test_rejects_other_reference_kind(self, bkd: Backend[Array]) -> None:
        transform = InverseCDFTransform(_joint(bkd))
        with pytest.raises(TypeError, match="UniformSymmetricCube"):
            transform.check_reference(UniformSymmetricCube(2))  # type: ignore[arg-type]

    def test_rejects_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        transform = InverseCDFTransform(_joint(bkd))
        with pytest.raises(ValueError, match="joint has 2"):
            transform.check_reference(UniformUnitCube(3))
        with pytest.raises(ValueError, match="transform has 2"):
            CubatureSequence(HaltonSampler(3, bkd), transform)

    def test_rejects_wrong_shape_samples(self, bkd: Backend[Array]) -> None:
        transform = InverseCDFTransform(_joint(bkd))
        with pytest.raises(ValueError, match=r"\(2, n\)"):
            transform.map_from_reference(bkd.full((3, 4), 0.5))

    def test_rejects_sampler_that_transforms_its_points(
        self, bkd: Backend[Array]
    ) -> None:
        joint = _joint(bkd)
        with pytest.raises(ValueError, match="no reference measure"):
            CubatureSequence(
                SobolSampler(2, bkd, distribution=joint), InverseCDFTransform(joint)
            )
