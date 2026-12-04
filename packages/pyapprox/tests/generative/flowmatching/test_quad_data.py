"""Built-in 1-D Gauss rules for flow matching, against closed forms.

The 3-point Gauss-Legendre rule on [0, 1] has nodes 1/2 and
1/2 +- sqrt(3/5)/2 with weights 5/18, 8/18, 5/18; the 3-point
probabilists' Gauss-Hermite rule for N(0, 1) has nodes 0 and +-sqrt(3)
with weights 2/3, 1/6, 1/6.
"""

from pyapprox.generative.flowmatching.quad_data import (
    gauss_hermite_rule,
    gauss_legendre_rule,
)
from pyapprox.util.backends.protocols import Array, Backend


class TestGaussRules:
    def test_legendre_on_unit_interval(self, bkd: Backend[Array]) -> None:
        nodes, weights = gauss_legendre_rule(bkd)(3)
        half_gap = 0.5 * (3.0 / 5.0) ** 0.5
        order = bkd.argsort(nodes)
        bkd.assert_allclose(
            nodes[order],
            bkd.asarray([0.5 - half_gap, 0.5, 0.5 + half_gap]),
            rtol=1e-14,
        )
        bkd.assert_allclose(
            weights[order], bkd.asarray([5.0, 8.0, 5.0]) / 18.0, rtol=1e-14
        )

    def test_hermite_for_standard_normal(self, bkd: Backend[Array]) -> None:
        nodes, weights = gauss_hermite_rule(bkd)(3)
        root = 3.0**0.5
        order = bkd.argsort(nodes)
        bkd.assert_allclose(
            nodes[order], bkd.asarray([-root, 0.0, root]), rtol=1e-14, atol=1e-14
        )
        bkd.assert_allclose(
            weights[order], bkd.asarray([1.0, 4.0, 1.0]) / 6.0, rtol=1e-14
        )

    def test_rules_grow_on_request(self, bkd: Backend[Array]) -> None:
        rule = gauss_legendre_rule(bkd)
        nodes_3, _ = rule(3)
        nodes_7, weights_7 = rule(7)
        assert nodes_3.shape == (3,)
        assert nodes_7.shape == weights_7.shape == (7,)
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(weights_7), (1,)), bkd.asarray([1.0]), rtol=1e-14
        )
