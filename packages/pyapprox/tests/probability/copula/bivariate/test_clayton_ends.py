"""Clayton copula in the tails and at the ends of the unit interval.

References are mpmath values at 400 digits of the textbook closed forms
evaluated at the float arguments (u^-theta reaches 1e6000).
"""

import math

import pytest

from pyapprox.probability.copula.bivariate.clayton import ClaytonCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

_INF = math.inf
_FIRST = [1e-300, 1e-20, 0.5, 1.0 - 1e-12, 0.3]
_SECOND = [0.3, 1e-20, 1.0 - 1e-12, 1e-20, 0.7]

# theta: (logpdf, h(first | second), h_inverse(first, second))
_REFERENCE = {
    0.1: (
        [
            -67.657872525258516025,
            37.889396374848426266,
            0.025995461748310689947,
            -4.5098600061826785375,
            -0.012965228511400098252,
        ],
        [
            3.7598162433516648267e-330,
            0.00051596014899220539546,
            0.46651649576843807257,
            0.99999999999998900024,
            0.2778807635320474277,
        ],
        [
            5.6214522685811520633e-274,
            7.6564468639088029514e-39,
            0.53252054471994881927,
            0.99999999990909292016,
            0.32235700005494903139,
        ],
    ),
    2.0: (
        [
            -1376.8405250947814926,
            45.417446197149160153,
            -0.28768207245003096615,
            -91.004791431090717845,
            -0.46316395165789577288,
        ],
        [
            3.7037037037037043933e-899,
            0.3535533905932737622,
            0.12500000000028124378,
            1.0,
            0.068823717712561611571,
        ],
        [
            2.999999999999999914e-101,
            2.1544346900319335642e-27,
            0.79370052598380604335,
            1.224758418347473161e-14,
            0.53352121746005474409,
        ],
    ),
    20.0: (
        [
            -13787.182606635706024,
            47.675272577456448847,
            -10.818421173454483695,
            -917.98951475987385217,
            -13.544759915591899162,
        ],
        [
            0.0,
            0.48296816446242277553,
            4.7683715821313834926e-7,
            1.0,
            1.8727831313542595209e-8,
        ],
        [
            1.5538424037693632848e-15,
            1.1158839925077484088e-21,
            0.96753177852342411033,
            3.9907998325694839991e-20,
            0.673739930864804881,
        ],
    ),
}


class TestTails:
    """Values in both tails against mpmath, no overflow at theta = 20."""

    @pytest.mark.parametrize("theta", sorted(_REFERENCE))
    def test_logpdf(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        u = bkd.asarray([_FIRST, _SECOND])
        expected = bkd.asarray([_REFERENCE[theta][0]])
        bkd.assert_allclose(copula.logpdf(u), expected, rtol=1e-12)

    @pytest.mark.parametrize("theta", sorted(_REFERENCE))
    def test_h_function(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        h = copula.h_function(bkd.asarray([_FIRST]), bkd.asarray([_SECOND]))
        expected = bkd.asarray([_REFERENCE[theta][1]])
        bkd.assert_allclose(h, expected, rtol=1e-11, atol=0.0)

    @pytest.mark.parametrize("theta", sorted(_REFERENCE))
    def test_h_inverse(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        u1 = copula.h_inverse(bkd.asarray([_FIRST]), bkd.asarray([_SECOND]))
        expected = bkd.asarray([_REFERENCE[theta][2]])
        bkd.assert_allclose(u1, expected, rtol=1e-11, atol=0.0)


class TestEnds:
    """One-sided limits where arguments are exactly 0 or 1."""

    @pytest.mark.parametrize("theta", [0.1, 2.0, 20.0])
    def test_logpdf(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        u = bkd.asarray(
            [[0.0, 0.3, 0.0, 0.0, 1.0, 1.0], [0.3, 0.0, 0.0, 1.0, 1.0, 0.3]]
        )
        expected = bkd.asarray(
            [
                [
                    -_INF,
                    -_INF,
                    _INF,
                    -_INF,
                    math.log1p(theta),
                    math.log1p(theta) + theta * math.log(0.3),
                ]
            ]
        )
        bkd.assert_allclose(copula.logpdf(u), expected, rtol=1e-14)

    @pytest.mark.parametrize("theta", [0.1, 2.0, 20.0])
    def test_h_function(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        u1 = bkd.asarray([[0.0, 0.3, 1.0, 0.0, 0.3]])
        u2 = bkd.asarray([[0.3, 0.0, 0.3, 0.0, 1.0]])
        expected = bkd.asarray([[0.0, 1.0, 1.0, 0.0, 0.3 ** (1.0 + theta)]])
        bkd.assert_allclose(copula.h_function(u1, u2), expected, rtol=1e-14)

    @pytest.mark.parametrize("theta", [0.1, 2.0, 20.0])
    def test_h_inverse(self, bkd: Backend[Array], theta: float) -> None:
        copula = ClaytonCopula(theta, bkd)
        v = bkd.asarray([[0.0, 1.0, 0.3, 0.3]])
        u2 = bkd.asarray([[0.3, 0.3, 0.0, 1.0]])
        expected = bkd.asarray([[0.0, 1.0, 0.0, 0.3 ** (1.0 / (1.0 + theta))]])
        bkd.assert_allclose(copula.h_inverse(v, u2), expected, rtol=1e-14)


class TestGradients:
    """The graph survives the tails, and the ends send no NaN into it."""

    @pytest.mark.parametrize("theta", [0.1, 2.0, 20.0])
    def test_h_function_in_u1_is_density(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """d h(u1 | u2) / du1 = c(u1, u2), at tail points and inside."""
        bkd = torch_bkd
        copula = ClaytonCopula(theta, bkd)
        u1 = bkd.asarray([[1e-8, 0.3, 1.0 - 1e-9, 0.6]])
        u2 = bkd.asarray([[0.4, 1e-8, 0.2, 0.6]])

        def h_of(flat: Array) -> Array:
            return bkd.flatten(copula.h_function(bkd.reshape(flat, (1, 4)), u2))

        dh = bkd.diag(bkd.jacobian(h_of, bkd.flatten(u1)))
        density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2], axis=0)))
        bkd.assert_allclose(dh, bkd.flatten(density), rtol=1e-10)

    @pytest.mark.parametrize("theta", [0.1, 2.0, 20.0])
    def test_finite_at_ends(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """Gradients of every method are finite with points at 0 and 1."""
        bkd = torch_bkd
        copula = ClaytonCopula(theta, bkd)
        first = bkd.asarray([[0.0, 1.0, 0.3, 0.0, 1.0]])
        second = bkd.asarray([[0.3, 0.3, 0.0, 0.0, 1.0]])

        def total(flat: Array) -> Array:
            a, b = bkd.reshape(flat[:5], (1, 5)), bkd.reshape(flat[5:], (1, 5))
            pair = bkd.concatenate([a, b], axis=0)
            inside = bkd.isfinite(copula.logpdf(pair))
            logpdf = bkd.where(inside, copula.logpdf(pair), 0.0)
            return bkd.reshape(
                bkd.sum(logpdf)
                + bkd.sum(copula.h_function(a, b))
                + bkd.sum(copula.h_inverse(a, b)),
                (1,),
            )

        grad = bkd.jacobian(total, bkd.concatenate([first, second], axis=1)[0])
        assert bool(bkd.all(bkd.isfinite(grad)))
