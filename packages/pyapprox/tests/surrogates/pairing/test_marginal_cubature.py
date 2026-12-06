"""Cubature for independent marginals: the tensor of their Gauss rules.

``cubature_for_marginals`` pairs each marginal with its orthonormal
polynomial and tensorizes that polynomial's Gauss rule mapped onto the
marginal's domain. It must reproduce the marginals' moments and the
points and weights of the existing marginal Gauss rules.
"""

import pytest

from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.surrogates.pairing.marginal_quadrature import (
    cubature_for_marginals,
    gauss_rule_for_marginal,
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
        samples, weights = cubature_for_marginals(_marginals(bkd), [10, 10, 10], bkd)
        moments = bkd.concatenate([samples, samples**2], axis=0)
        means = bkd.asarray([0.5 + 2.0 / 7.0, 1.0, 0.5])
        variances = bkd.asarray([10.0 / (49.0 * 8.0), 4.0, 25.0 / 12.0])
        expected = bkd.concatenate([means, variances + means**2])[:, None]
        bkd.assert_allclose(quadrature_sum(moments, weights, bkd), expected, rtol=1e-13)

    def test_matches_marginal_gauss_rules(self, bkd: Backend[Array]) -> None:
        marginals = _marginals(bkd)
        npoints_1d = [3, 4, 2]
        samples, weights = cubature_for_marginals(marginals, npoints_1d, bkd)
        rules_1d = [
            gauss_rule_for_marginal(m, n, bkd) for m, n in zip(marginals, npoints_1d)
        ]
        expected_samples = cartesian_product_samples(
            [bkd.flatten(points) for points, _ in rules_1d], bkd
        )
        expected_weights = outer_product_weights(
            [bkd.flatten(w) for _, w in rules_1d], bkd
        )
        bkd.assert_allclose(samples, expected_samples, rtol=1e-14, atol=1e-14)
        bkd.assert_allclose(weights, expected_weights, rtol=1e-14)

    def test_shapes(self, bkd: Backend[Array]) -> None:
        samples, weights = cubature_for_marginals(_marginals(bkd), [2, 3, 4], bkd)
        assert samples.shape == (3, 24)
        assert weights.shape == (24,)

    def test_rejects_length_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="same length"):
            cubature_for_marginals(_marginals(bkd), [3, 3], bkd)


class TestMarginalSubsetRules:
    def test_subset_integrates_product_of_chosen_marginals(
        self, bkd: Backend[Array]
    ) -> None:
        provider = marginal_subset_rules(_marginals(bkd), [5, 5, 5], bkd)
        rule = provider([2, 0])
        assert rule.nvars() == 2
        # E[x2 * x0] = E[x2] E[x0] = 0.5 * (0.5 + 2/7)
        bkd.assert_allclose(
            rule.integrate(lambda s: s[0:1] * s[1:2]),
            bkd.asarray([[0.5 * (0.5 + 2.0 / 7.0)]]),
            rtol=1e-13,
        )

    def test_rejects_length_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="same length"):
            marginal_subset_rules(_marginals(bkd), [3, 3], bkd)
