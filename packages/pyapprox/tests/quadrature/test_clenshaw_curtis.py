"""Clenshaw-Curtis quadrature on [-1, 1] with probability weights.

The n = 2^l + 1 point rule is exact for polynomials of degree n - 1 under
the uniform probability measure (E[x^k] = 1/(k+1) for even k), its nodes
are nested across levels, and only counts 1 and 2^l + 1 are valid.
"""

import pytest

from pyapprox.quadrature.clenshaw_curtis import ClenshawCurtisQuadratureRule
from pyapprox.util.backends.protocols import Array, Backend


class TestClenshawCurtis:
    def test_probability_weights_and_shapes(self, bkd: Backend[Array]) -> None:
        points, weights = ClenshawCurtisQuadratureRule(bkd)(9)
        assert points.shape == (1, 9)
        assert weights.shape == (9, 1)
        bkd.assert_allclose(
            bkd.sum(weights, keepdims=True), bkd.ones((1, 1)), rtol=1e-14
        )

    @pytest.mark.parametrize("degree", [0, 2, 4, 6, 8])
    def test_exact_for_even_monomials(self, bkd: Backend[Array], degree: int) -> None:
        points, weights = ClenshawCurtisQuadratureRule(bkd)(9)
        mean = bkd.dot(points**degree, weights)
        bkd.assert_allclose(mean, bkd.asarray([[1.0 / (degree + 1)]]), rtol=1e-13)

    def test_nested(self, bkd: Backend[Array]) -> None:
        rule = ClenshawCurtisQuadratureRule(bkd)
        coarse, _ = rule(5)
        fine, _ = rule(9)
        # Points come in polynomial ordering: the coarse rule's points lead.
        bkd.assert_allclose(fine[:, :5], coarse, atol=1e-15)

    def test_single_point_is_midpoint(self, bkd: Backend[Array]) -> None:
        points, weights = ClenshawCurtisQuadratureRule(bkd)(1)
        bkd.assert_allclose(points, bkd.zeros((1, 1)))
        bkd.assert_allclose(weights, bkd.ones((1, 1)))

    def test_store_returns_cached_rule(self, numpy_bkd: Backend[Array]) -> None:
        rule = ClenshawCurtisQuadratureRule(numpy_bkd, store=True)
        assert rule(5)[0] is rule(5)[0]

    def test_rejects_invalid_count(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="2\\^l \\+ 1"):
            ClenshawCurtisQuadratureRule(bkd)(4)
