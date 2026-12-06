"""Frank copula at the ends of the unit interval, its gradients, and
Kendall's tau in closed form.

Values in both tails against CDF-derived references, theta = +-50
included, are in ``test_copula_references.py``. Here the ends are
checked against the closed forms the CDF gives on each edge,
``c(0, u2) = theta e^{-theta u2} / (1 - e^{-theta})`` and
``h(u1 | 0) = (1 - e^{-theta u1}) / (1 - e^{-theta})``, with the radial
symmetry ``c(u1, u2) = c(1 - u1, 1 - u2)``.
"""

import math

import pytest

from pyapprox.probability.copula.bivariate.frank import FrankCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.copula_reference import KENDALL_TAU

# -1 is the last theta of the reflected form, -0.999 the signed form
# beside it.
_THETAS = [-10.0, -1.0, -0.999, 0.5, 10.0, 50.0]


def _log_edge_density(theta: float, u2: float) -> float:
    """``log c(0, u2)``; ``theta / (1 - e^{-theta}) > 0`` for either sign."""
    return math.log(theta / -math.expm1(-theta)) - theta * u2


class TestEnds:
    """Methods at points with a coordinate exactly 0 or 1."""

    @pytest.mark.parametrize("theta", _THETAS)
    def test_logpdf(self, bkd: Backend[Array], theta: float) -> None:
        u = bkd.asarray(
            [
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.3],
                [0.3, 0.0, 1.0, 0.3, 1.0, 0.0, 0.0],
            ]
        )
        expected = bkd.asarray(
            [
                [
                    _log_edge_density(theta, 0.3),
                    _log_edge_density(theta, 0.0),
                    _log_edge_density(theta, 1.0),
                    _log_edge_density(theta, 0.7),
                    _log_edge_density(theta, 0.0),
                    _log_edge_density(theta, 1.0),
                    _log_edge_density(theta, 0.3),
                ]
            ]
        )
        copula = FrankCopula(theta, bkd)
        bkd.assert_allclose(copula.logpdf(u), expected, rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_function(self, bkd: Backend[Array], theta: float) -> None:
        """h(0 | .) = 0, h(1 | .) = 1, and the edges u2 = 0 and u2 = 1."""
        on_zero = math.expm1(-theta * 0.3) / math.expm1(-theta)
        on_one = math.exp(-theta * 0.7) * math.expm1(-theta * 0.3) / math.expm1(-theta)
        copula = FrankCopula(theta, bkd)
        u1 = bkd.asarray([[0.0, 1.0, 0.3, 0.3]])
        u2 = bkd.asarray([[0.4, 0.4, 0.0, 1.0]])
        bkd.assert_allclose(
            copula.h_function(u1, u2),
            bkd.asarray([[0.0, 1.0, on_zero, on_one]]),
            rtol=1e-13,
            atol=1e-15,
        )

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_inverse(self, bkd: Backend[Array], theta: float) -> None:
        """v = 0, 1 give 0, 1; on u2 = 0 the inverse of the edge h."""
        on_zero = -math.log1p(0.3 * math.expm1(-theta)) / theta
        copula = FrankCopula(theta, bkd)
        v = bkd.asarray([[0.0, 1.0, 0.0, 1.0, 0.3]])
        u2 = bkd.asarray([[0.4, 0.4, 0.0, 1.0, 0.0]])
        bkd.assert_allclose(
            copula.h_inverse(v, u2),
            bkd.asarray([[0.0, 1.0, 0.0, 1.0, on_zero]]),
            rtol=1e-13,
        )

    @pytest.mark.parametrize("theta", _THETAS)
    def test_round_trip(self, bkd: Backend[Array], theta: float) -> None:
        """h_inverse(h(u1 | u2), u2) = u1 where u1 is well determined,
        on both edges u2 = 0, 1, in the lower tail and inside.

        u1 given h holds only eps / (u1 c(u1, u2)) relative, so points
        far from the diagonal at theta = 50 are left out: at (0.6, 0.2)
        c is 1e-7 and h is within e^{-20} of 1, costing 2e-9.
        """
        copula = FrankCopula(theta, bkd)
        u1 = bkd.asarray([[1e-300, 1e-20, 0.01, 0.99, 0.6, 0.3]])
        u2 = bkd.asarray([[0.5, 0.9, 0.0, 1.0, 0.65, 0.28]])
        recovered = copula.h_inverse(copula.h_function(u1, u2), u2)
        bkd.assert_allclose(recovered, u1, rtol=1e-12)


class TestGradients:
    """The graph survives the tails, and the ends send no NaN into it."""

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_function_in_u1_is_density(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """d h(u1 | u2) / du1 = c(u1, u2), at tail points, ends and inside.

        Where h is within c of 1 (theta = 50 at (1 - 1e-9, 0.2), c = 2e-16)
        the derivative is a difference of terms of size theta / 2, so it is
        accurate to about theta eps absolute: hence the atol.
        """
        bkd = torch_bkd
        copula = FrankCopula(theta, bkd)
        u1 = bkd.asarray([[1e-20, 0.3, 1.0 - 1e-9, 0.6, 0.0, 1.0]])
        u2 = bkd.asarray([[0.4, 1e-20, 0.2, 0.6, 0.5, 1.0]])

        def h_of(flat: Array) -> Array:
            return bkd.flatten(copula.h_function(bkd.reshape(flat, (1, 6)), u2))

        dh = bkd.diag(bkd.jacobian(h_of, bkd.flatten(u1)))
        density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2], axis=0)))
        bkd.assert_allclose(dh, bkd.flatten(density), rtol=1e-10, atol=1e-13)

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_inverse_in_v_is_reciprocal_density(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """d h_inverse(v, u2) / dv = 1 / c(h_inverse(v, u2), u2), both
        branches of h_inverse included (theta = 50, v near 1)."""
        bkd = torch_bkd
        copula = FrankCopula(theta, bkd)
        v = bkd.asarray([[1e-20, 0.3, 0.5, 0.99, 0.999999]])
        u2 = bkd.asarray([[0.4, 0.1, 0.9, 0.5, 0.2]])

        def inverse_of(flat: Array) -> Array:
            return bkd.flatten(copula.h_inverse(bkd.reshape(flat, (1, 5)), u2))

        du1 = bkd.diag(bkd.jacobian(inverse_of, bkd.flatten(v)))
        u1 = copula.h_inverse(v, u2)
        density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2], axis=0)))
        bkd.assert_allclose(du1, 1.0 / bkd.flatten(density), rtol=1e-10)

    @pytest.mark.parametrize("theta", _THETAS)
    def test_finite_at_ends(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """Gradients of every method are finite with points at 0 and 1."""
        bkd = torch_bkd
        copula = FrankCopula(theta, bkd)
        first = bkd.asarray([[0.0, 1.0, 0.3, 0.0, 1.0]])
        second = bkd.asarray([[0.3, 0.3, 0.0, 0.0, 1.0]])

        def total(flat: Array) -> Array:
            a, b = bkd.reshape(flat[:5], (1, 5)), bkd.reshape(flat[5:], (1, 5))
            pair = bkd.concatenate([a, b], axis=0)
            return bkd.reshape(
                bkd.sum(copula.logpdf(pair))
                + bkd.sum(copula.h_function(a, b))
                + bkd.sum(copula.h_inverse(a, b)),
                (1,),
            )

        grad = bkd.jacobian(total, bkd.concatenate([first, second], axis=1)[0])
        assert bool(bkd.all(bkd.isfinite(grad)))


class TestKendallTau:
    @pytest.mark.parametrize("theta, tau", KENDALL_TAU["frank"])
    def test_against_debye_reference(
        self, bkd: Backend[Array], theta: float, tau: float
    ) -> None:
        """mpmath's 1 - 4 (1 - D_1(theta)) / theta, at 60 digits."""
        copula = FrankCopula(theta, bkd)
        bkd.assert_allclose(
            bkd.reshape(copula.kendall_tau(), (1,)), bkd.asarray([tau]), rtol=1e-13
        )

    @pytest.mark.parametrize("theta", [1e-3, -1e-3, 1e-8])
    def test_small_theta_series(self, bkd: Backend[Array], theta: float) -> None:
        """tau = theta/9 - theta^3/900 + O(theta^5), from D_1's series
        1 - x/4 + x^2/36 - x^4/3600. The textbook form with
        ``t / (e^t - 1)`` was 3e-6 off at theta = 1e-3 and meaningless at
        1e-6."""
        copula = FrankCopula(theta, bkd)
        expected = theta / 9.0 - theta**3 / 900.0
        bkd.assert_allclose(
            bkd.reshape(copula.kendall_tau(), (1,)),
            bkd.asarray([expected]),
            rtol=1e-14,
        )
