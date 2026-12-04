"""Cubature for independent marginals: canonical Gauss rules pushed forward.

``cubature_for_marginals`` pairs each marginal with its orthonormal
polynomial, takes the tensor of the polynomials' Gauss rules on their
canonical domains as the reference rule, and maps each variable onto its
marginal's domain. It must reproduce the marginals' moments and the
points and weights of the existing marginal Gauss rules.
"""

import pytest

from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.quadrature.measures import ProductReference, UniformSymmetricCube
from pyapprox.quadrature.pushforward import PushforwardMeasure
from pyapprox.quadrature.subset_rules import ProductMeasure
from pyapprox.surrogates.affine.marginal_bases import polynomial_for_marginal
from pyapprox.surrogates.affine.marginal_quadrature import (
    CanonicalMarginalReference,
    MarginalCanonicalTransform,
    cubature_for_marginals,
    marginal_canonical_rule,
    marginal_gauss_rule,
    marginal_subset_rules,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import cartesian_product_samples, outer_product_weights


def _marginals(bkd: Backend[Array]) -> list[MarginalProtocol[Array]]:
    return [
        BetaMarginal(2.0, 5.0, bkd, lb=0.5, ub=1.5),
        GaussianMarginal(1.0, 2.0, bkd),
        UniformMarginal(-2.0, 3.0, bkd),
    ]


class TestCubatureForMarginals:
    def test_means_and_variances(self, bkd: Backend[Array]) -> None:
        cubature = cubature_for_marginals(_marginals(bkd), [10, 10, 10], bkd)

        def moments(samples: Array) -> Array:
            return bkd.concatenate([samples, samples**2], axis=0)

        means = bkd.asarray([0.5 + 2.0 / 7.0, 1.0, 0.5])
        variances = bkd.asarray([10.0 / (49.0 * 8.0), 4.0, 25.0 / 12.0])
        expected = bkd.concatenate([means, variances + means**2])[:, None]
        bkd.assert_allclose(cubature.integrate(moments), expected, rtol=1e-13)

    def test_matches_marginal_gauss_rules(self, bkd: Backend[Array]) -> None:
        marginals = _marginals(bkd)
        npoints_1d = [3, 4, 2]
        samples, weights = cubature_for_marginals(marginals, npoints_1d, bkd)()
        rules_1d = [
            marginal_gauss_rule(m, bkd)(n) for m, n in zip(marginals, npoints_1d)
        ]
        expected_samples = cartesian_product_samples(
            [bkd.flatten(points) for points, _ in rules_1d], bkd
        )
        expected_weights = outer_product_weights(
            [bkd.flatten(w) for _, w in rules_1d], bkd
        )
        bkd.assert_allclose(samples, expected_samples, rtol=1e-14, atol=1e-14)
        bkd.assert_allclose(weights, expected_weights, rtol=1e-14)

    def test_measure_is_the_marginals_pushed_forward(self, bkd: Backend[Array]) -> None:
        cubature = cubature_for_marginals(_marginals(bkd), [2, 2, 2], bkd)
        measure = cubature.measure()
        assert isinstance(measure, PushforwardMeasure)
        assert isinstance(measure.reference, ProductReference)
        assert measure.reference.nvars == 3
        assert all(
            isinstance(factor, CanonicalMarginalReference)
            for factor in measure.reference.factors
        )
        assert isinstance(measure.transform, MarginalCanonicalTransform)

    def test_rejects_length_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="same length"):
            cubature_for_marginals(_marginals(bkd), [3, 3], bkd)


class TestMarginalSubsetRules:
    def test_subset_measure_is_product_of_chosen_marginals(
        self, bkd: Backend[Array]
    ) -> None:
        provider = marginal_subset_rules(_marginals(bkd), [5, 5, 5], bkd)
        rule = provider([2, 0])
        measure = rule.measure()
        assert isinstance(measure, ProductMeasure)
        assert len(measure.factors) == 2
        # E[x2 * x0] = E[x2] E[x0] = 0.5 * (0.5 + 2/7)
        bkd.assert_allclose(
            rule.integrate(lambda s: s[0:1] * s[1:2]),
            bkd.asarray([[0.5 * (0.5 + 2.0 / 7.0)]]),
            rtol=1e-13,
        )

    def test_rejects_length_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="same length"):
            marginal_subset_rules(_marginals(bkd), [3, 3], bkd)


class TestMarginalCanonicalTransform:
    def test_rejects_reference_from_other_pairings(self, bkd: Backend[Array]) -> None:
        marginals = _marginals(bkd)
        pairings = [polynomial_for_marginal(m, bkd) for m in marginals]
        others = [polynomial_for_marginal(m, bkd) for m in marginals]
        rule = marginal_canonical_rule(pairings, [2, 2, 2], bkd)
        with pytest.raises(ValueError, match="different pairings"):
            MarginalCanonicalTransform(others, bkd).check_reference(
                rule.reference_measure()
            )

    def test_rejects_other_factor_count(self, bkd: Backend[Array]) -> None:
        pairings = [polynomial_for_marginal(m, bkd) for m in _marginals(bkd)]
        rule = marginal_canonical_rule(pairings[:2], [2, 2], bkd)
        with pytest.raises(ValueError, match="2 factors"):
            MarginalCanonicalTransform(pairings, bkd).check_reference(
                rule.reference_measure()
            )

    def test_rejects_non_product_reference(self, bkd: Backend[Array]) -> None:
        pairings = [polynomial_for_marginal(m, bkd) for m in _marginals(bkd)]
        transform = MarginalCanonicalTransform(pairings, bkd)
        with pytest.raises(TypeError, match="UniformSymmetricCube"):
            transform.check_reference(UniformSymmetricCube(3))  # type: ignore[arg-type]

    def test_rejects_foreign_factor(self, bkd: Backend[Array]) -> None:
        pairing = polynomial_for_marginal(UniformMarginal(0.0, 1.0, bkd), bkd)
        reference = ProductReference(1, (UniformSymmetricCube(1),))
        with pytest.raises(TypeError, match="factor 0"):
            MarginalCanonicalTransform([pairing], bkd).check_reference(reference)

    def test_rejects_wrong_nvars_samples(self, bkd: Backend[Array]) -> None:
        pairings = [polynomial_for_marginal(m, bkd) for m in _marginals(bkd)]
        with pytest.raises(ValueError, match=r"\(3, n\)"):
            MarginalCanonicalTransform(pairings, bkd).map_from_reference(
                bkd.zeros((2, 4))
            )


class TestMarginalCanonicalRule:
    def test_rejects_length_mismatch(self, bkd: Backend[Array]) -> None:
        pairings = [polynomial_for_marginal(m, bkd) for m in _marginals(bkd)]
        with pytest.raises(ValueError, match="same length"):
            marginal_canonical_rule(pairings, [2, 2], bkd)


class TestCanonicalMarginalReference:
    def test_rejects_multivariate(self, bkd: Backend[Array]) -> None:
        pairing = polynomial_for_marginal(UniformMarginal(0.0, 1.0, bkd), bkd)
        with pytest.raises(ValueError, match="must be 1"):
            CanonicalMarginalReference(2, pairing)
