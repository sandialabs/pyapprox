"""Gumbel copula at the ends, at independence, and the derivatives of
its closed-form h-function inverse.

Values in both tails against CDF-derived references (theta = 1 + 1e-6
to 50) are in ``test_copula_references.py``. Here: the one-sided limits
at u = 0 and 1, theta = 1 as exact independence, h(h_inverse(v)) = v,
and torch derivatives of h_inverse against the implicit-function
formulas built from h_function, which is closed form and independent
of the Wright omega route.
"""

import math
from typing import Callable

import pytest

from pyapprox.probability.copula.bivariate.gumbel import GumbelCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

_INF = math.inf
_THETAS = [1.0 + 1e-6, 1.5, 10.0, 50.0]


class TestEnds:
    """One-sided limits where arguments are exactly 0 or 1 (theta > 1)."""

    @pytest.mark.parametrize("theta", _THETAS)
    def test_logpdf(self, bkd: Backend[Array], theta: float) -> None:
        """-inf on every edge; the corners take the diagonal limit +inf."""
        copula = GumbelCopula(theta, bkd)
        u = bkd.asarray(
            [
                [0.0, 0.3, 1.0, 0.3, 0.0, 1.0, 0.0, 1.0],
                [0.3, 0.0, 0.3, 1.0, 0.0, 1.0, 1.0, 0.0],
            ]
        )
        expected = bkd.asarray([[-_INF, -_INF, -_INF, -_INF, _INF, _INF, -_INF, -_INF]])
        bkd.assert_allclose(copula.logpdf(u), expected, rtol=0.0)

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_function(self, bkd: Backend[Array], theta: float) -> None:
        copula = GumbelCopula(theta, bkd)
        u1 = bkd.asarray([[0.0, 1.0, 0.3, 0.3, 0.0, 1.0]])
        u2 = bkd.asarray([[0.4, 0.4, 0.0, 1.0, 0.0, 1.0]])
        expected = bkd.asarray([[0.0, 1.0, 1.0, 0.0, 0.0, 1.0]])
        bkd.assert_allclose(copula.h_function(u1, u2), expected, rtol=0.0)

    @pytest.mark.parametrize("theta", _THETAS)
    def test_h_inverse(self, bkd: Backend[Array], theta: float) -> None:
        copula = GumbelCopula(theta, bkd)
        v = bkd.asarray([[0.0, 1.0, 0.3, 0.3]])
        u2 = bkd.asarray([[0.4, 0.4, 0.0, 1.0]])
        expected = bkd.asarray([[0.0, 1.0, 0.0, 1.0]])
        bkd.assert_allclose(copula.h_inverse(v, u2), expected, rtol=0.0)


class TestIndependence:
    """theta = 1 is the independence copula, at the ends included."""

    def test_every_method(self, bkd: Backend[Array]) -> None:
        """h = u1 to the rounding of exp(-x1): eps |log u1| at 1e-300."""
        copula = GumbelCopula(1.0, bkd)
        first = bkd.asarray([[0.3, 1e-300, 1.0, 1.0, 0.0, 0.7, 0.2]])
        second = bkd.asarray([[0.6, 0.4, 1.0, 0.4, 0.0, 0.0, 1.0]])
        u = bkd.concatenate([first, second], axis=0)
        bkd.assert_allclose(copula.logpdf(u), bkd.zeros((1, 7)), atol=1e-15)
        bkd.assert_allclose(copula.h_function(first, second), first, rtol=2e-13)
        bkd.assert_allclose(copula.h_inverse(first, second), first, rtol=0.0)


class TestInverse:
    @pytest.mark.parametrize("theta", _THETAS)
    def test_residual(self, bkd: Backend[Array], theta: float) -> None:
        """h(h_inverse(v, u2), u2) = v over u2 in {1e-12, 0.3, 1 - 1e-9}.

        The residual, not the error in u1, is the measure: at large
        theta with u1 far above u2, h barely depends on u1. A float u1
        moves h by up to ``c u1 eps / 2`` from its last bit, which
        dominates where u1 is near 1 (u2 = 1 - 1e-9 gives u1 = 1 - 1e-9
        at v = 0.3: 1e-6 relative at theta = 50); the tolerance adds
        twice that to 1e-13.
        """
        copula = GumbelCopula(theta, bkd)
        v_values = [1e-12, 1e-3, 0.3, 0.7, 0.999]
        u2_values = [1e-12, 0.3, 1.0 - 1e-9]
        v = bkd.asarray([[vv for _ in u2_values for vv in v_values]])
        u2 = bkd.asarray([[uu for uu in u2_values for _ in v_values]])
        u1 = copula.h_inverse(v, u2)
        density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2], axis=0)))
        allowed = 1e-13 * v + 2.2e-16 * density * u1
        residual = bkd.abs(copula.h_function(u1, u2) - v)
        assert bool(bkd.all(residual <= allowed)), bkd.max(residual / allowed)

    def test_near_one(self, bkd: Backend[Array]) -> None:
        """At theta = 50 and u2 = 1e-12, v -> 1 drives a down onto x2
        (x1 << x2: a/x2 = 1 + (x1/x2)^50 / 50), where rounding can leave
        a <= x2 and the limit u1 = 1 is taken. Every result is in
        [0, 1], and its residual within u1's last bit (test_residual)."""
        copula = GumbelCopula(50.0, bkd)
        exponents = [float(k) for k in range(1, 16)]
        v = bkd.asarray([[1.0 - 10.0**-k for k in exponents]])
        u2 = bkd.full((1, len(exponents)), 1e-12)
        u1 = copula.h_inverse(v, u2)
        assert bool(bkd.all((u1 >= 0.0) & (u1 <= 1.0)))
        density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2], axis=0)))
        allowed = 1e-13 * v + 2.2e-16 * density * u1
        residual = bkd.abs(copula.h_function(u1, u2) - v)
        assert bool(bkd.all(residual <= allowed)), bkd.max(residual / allowed)


def _with_theta(
    bkd: AutodiffBackend[Array],
    copula: GumbelCopula[Array],
    fun: Callable[[], Array],
) -> Callable[[Array], Array]:
    """``theta -> fun()`` with the copula's theta set to the traced value."""

    def of_theta(theta: Array) -> Array:
        copula.hyp_list().set_active_values(theta)
        return bkd.flatten(fun())

    return of_theta


class TestInverseDerivatives:
    """torch derivatives of h_inverse against the implicit function
    theorem on h(u1, u2; theta) = v: du1/dv = 1/c,
    du1/du2 = -h_u2 / c, du1/dtheta = -h_theta / c."""

    @pytest.mark.parametrize("theta", _THETAS)
    def test_first_derivatives(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """Near independence the u2- and theta-derivatives are O(theta - 1)
        differences of O(1) terms in both the autodiff value and the
        implicit formula, so each carries about eps / (theta - 1)
        (1.6e-9 measured at theta = 1 + 1e-6): their tolerance scales so.
        """
        bkd = torch_bkd
        near_one = 1e-12 + 2e-14 / (theta - 1.0)
        copula = GumbelCopula(theta, bkd)
        v = bkd.asarray([[1e-6, 0.3, 0.8]])
        u2 = bkd.asarray([[0.2, 0.5, 1e-6]])
        u1 = copula.h_inverse(v, u2)
        density = bkd.flatten(bkd.exp(copula.logpdf(bkd.concatenate([u1, u2]))))

        def inverse_in_v(flat: Array) -> Array:
            return bkd.flatten(copula.h_inverse(bkd.reshape(flat, (1, 3)), u2))

        def inverse_in_u2(flat: Array) -> Array:
            return bkd.flatten(copula.h_inverse(v, bkd.reshape(flat, (1, 3))))

        def h_in_u2(flat: Array) -> Array:
            return bkd.flatten(copula.h_function(u1, bkd.reshape(flat, (1, 3))))

        du1_dv = bkd.diag(bkd.jacobian(inverse_in_v, bkd.flatten(v)))
        bkd.assert_allclose(du1_dv, 1.0 / density, rtol=1e-12)
        du1_du2 = bkd.diag(bkd.jacobian(inverse_in_u2, bkd.flatten(u2)))
        h_u2 = bkd.diag(bkd.jacobian(h_in_u2, bkd.flatten(u2)))
        bkd.assert_allclose(du1_du2, -h_u2 / density, rtol=near_one)

        theta0 = bkd.asarray([theta])
        du1_dtheta = bkd.jacobian(
            _with_theta(bkd, copula, lambda: copula.h_inverse(v, u2)), theta0
        )
        h_theta = bkd.jacobian(
            _with_theta(bkd, copula, lambda: copula.h_function(u1, u2)), theta0
        )
        bkd.assert_allclose(
            bkd.flatten(du1_dtheta), -bkd.flatten(h_theta) / density, rtol=near_one
        )

    @pytest.mark.parametrize("theta", [1.5, 10.0])
    def test_second_derivative_in_theta(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """d2 u1 / dtheta2 against a central difference of the implicit
        first derivative -h_theta / c. Dropping the Halley step's
        second-order term (a Newton step) fails this."""
        bkd = torch_bkd
        copula = GumbelCopula(theta, bkd)
        v = bkd.asarray([[0.3]])
        u2 = bkd.asarray([[0.4]])

        def implicit_first(value: float) -> float:
            copula.hyp_list().set_active_values(bkd.asarray([value]))
            u1 = copula.h_inverse(v, u2)
            density = bkd.exp(copula.logpdf(bkd.concatenate([u1, u2])))
            h_theta = bkd.jacobian(
                _with_theta(bkd, copula, lambda: copula.h_function(u1, u2)),
                bkd.asarray([value]),
            )
            return bkd.to_float(-bkd.flatten(h_theta)[0] / bkd.flatten(density)[0])

        delta = 1e-5 * theta
        reference = (implicit_first(theta + delta) - implicit_first(theta - delta)) / (
            2.0 * delta
        )

        def u1_of_theta(theta_arr: Array) -> Array:
            copula.hyp_list().set_active_values(theta_arr)
            return bkd.sum(copula.h_inverse(v, u2))

        second = bkd.hvp(u1_of_theta, bkd.asarray([theta]), bkd.asarray([1.0]))
        bkd.assert_allclose(second, bkd.asarray([reference]), rtol=1e-6)

    @pytest.mark.parametrize("theta", [1.0, *_THETAS])
    def test_finite_at_ends(
        self, torch_bkd: AutodiffBackend[Array], theta: float
    ) -> None:
        """Gradients of every method are finite with points at 0 and 1."""
        bkd = torch_bkd
        copula = GumbelCopula(theta, bkd)
        first = bkd.asarray([[0.0, 1.0, 0.3, 0.0, 1.0, 0.3]])
        second = bkd.asarray([[0.3, 0.3, 0.0, 0.0, 1.0, 1.0]])

        def total(flat: Array) -> Array:
            a, b = bkd.reshape(flat[:6], (1, 6)), bkd.reshape(flat[6:], (1, 6))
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
