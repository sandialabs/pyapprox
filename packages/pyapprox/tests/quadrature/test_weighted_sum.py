"""The integrate() contract: values (nqoi, nsamples) in, (nqoi, 1) out.

A function returning (nsamples, nqoi) used to broadcast against the
weights into an (nsamples,)-long result without an error; quadrature_sum
now raises instead. Checked on the helper and through the Stroud rules,
whose point sets are built without in-place writes.
"""

import pytest

from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.cubature import StroudCdD2, StroudCdD3, StroudCdD5
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.pushforward import Cubature
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend


class TestQuadratureSum:
    def test_two_qois(self, bkd: Backend[Array]) -> None:
        values = bkd.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        weights = bkd.asarray([0.5, 0.25, 0.25])
        bkd.assert_allclose(
            quadrature_sum(values, weights, bkd),
            bkd.asarray([[1.75], [4.75]]),
            rtol=1e-15,
        )

    def test_rejects_samples_as_rows(self, bkd: Backend[Array]) -> None:
        values = bkd.ones((3, 1))
        with pytest.raises(ValueError, match=r"\(nqoi, 3\)"):
            quadrature_sum(values, bkd.ones((3,)), bkd)

    def test_rejects_one_dimensional_values(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"\(nqoi, 3\)"):
            quadrature_sum(bkd.ones((3,)), bkd.ones((3,)), bkd)


class TestStroudRules:
    """Means over [-1, 1]^d of functions each rule integrates exactly."""

    @pytest.mark.parametrize("nvars", [1, 2, 3])
    def test_degree_two(self, bkd: Backend[Array], nvars: int) -> None:
        rule = StroudCdD2(bkd, nvars)

        def fun(samples: Array) -> Array:
            ones = bkd.ones((1, samples.shape[1]))
            return bkd.concatenate(
                [ones, bkd.sum(samples**2, axis=0, keepdims=True)], axis=0
            )

        # E[x^2] = 1/3 per variable under the uniform measure
        bkd.assert_allclose(
            rule.integrate(fun),
            bkd.asarray([[1.0], [nvars / 3.0]]),
            rtol=1e-13,
        )

    @pytest.mark.parametrize("nvars", [1, 2, 3])
    def test_degree_three(self, bkd: Backend[Array], nvars: int) -> None:
        rule = StroudCdD3(bkd, nvars)

        def fun(samples: Array) -> Array:
            return bkd.sum(samples**2 + samples**3, axis=0, keepdims=True)

        bkd.assert_allclose(
            rule.integrate(fun),
            bkd.asarray([[nvars / 3.0]]),
            rtol=1e-13,
        )

    @pytest.mark.parametrize("nvars", [2, 3])
    def test_degree_five(self, bkd: Backend[Array], nvars: int) -> None:
        rule = StroudCdD5(bkd, nvars)

        def fun(samples: Array) -> Array:
            # sum x_i^4 + x_0^2 x_1^2: E[x^4] = 1/5, E[x^2 y^2] = 1/9
            quartic = bkd.sum(samples**4, axis=0, keepdims=True)
            return quartic + samples[0:1] ** 2 * samples[1:2] ** 2

        bkd.assert_allclose(
            rule.integrate(fun),
            bkd.asarray([[nvars / 5.0 + 1.0 / 9.0]]),
            rtol=1e-13,
        )

    def test_degree_five_point_count(self, bkd: Backend[Array]) -> None:
        samples, weights = StroudCdD5(bkd, 3)()
        assert samples.shape == (3, 19)
        assert weights.shape == (19,)

    @pytest.mark.parametrize("rule_class", [StroudCdD2, StroudCdD3, StroudCdD5])
    def test_probability_weights_on_symmetric_cube(
        self, bkd: Backend[Array], rule_class: type[StroudCdD2[Array]]
    ) -> None:
        rule = rule_class(bkd, 3)
        _, weights = rule()
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))
        assert rule.reference_measure() == UniformSymmetricCube(3)

    def test_pushed_forward_onto_box(self, bkd: Backend[Array]) -> None:
        # Mean of x^2 y^2 under U[0, 2] x U[1, 4]: (4/3) * 7
        cubature = Cubature(
            StroudCdD5(bkd, 2),
            BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd),
        )
        bkd.assert_allclose(
            cubature.integrate(lambda x: x[0:1] ** 2 * x[1:2] ** 2),
            bkd.asarray([[28.0 / 3.0]]),
            rtol=1e-13,
        )
