"""Clayton and Frank at theta = 0, their independence member.

Both store theta itself with 0 inside its bounds. At theta = 0 every
method is the independence copula, and its derivative in theta is the
one the first-order expansion of the CDF gives, so an optimizer can
leave 0. Those expansions, derived from the CDFs and independent of
the code:

- Clayton: ``C = u1 u2 (1 + theta l1 l2) + O(theta^2)``, ``l = -log u``,
  so ``d log c / dtheta = (1 - l1)(1 - l2)`` and
  ``dh / dtheta = -u1 l1 (1 - l2)``;
- Frank: ``C = u1 u2 (1 + (theta/2)(1 - u1)(1 - u2)) + O(theta^2)`` (FGM
  with alpha = theta/2), so ``d log c / dtheta = (1 - 2 u1)(1 - 2 u2) / 2``
  and ``dh / dtheta = u1 (1 - u1)(1 - 2 u2) / 2``;

and for both ``du1 / dtheta = -dh / dtheta`` at u1 = v (c = 1 there).
"""

import math
from typing import Callable, List, Protocol

import numpy as np
import pytest
from scipy import optimize

from pyapprox.probability.copula.bivariate.clayton import ClaytonCopula
from pyapprox.probability.copula.bivariate.frank import FrankCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import HyperParameterList


class _Copula(Protocol[Array]):
    def logpdf(self, u: Array) -> Array: ...

    def h_function(self, u1: Array, u2: Array) -> Array: ...

    def h_inverse(self, v: Array, u2: Array) -> Array: ...

    def hyp_list(self) -> HyperParameterList[Array]: ...

    def sample(self, nsamples: int) -> Array: ...


def _make(family: str, theta: float, bkd: Backend[Array]) -> _Copula[Array]:
    if family == "clayton":
        return ClaytonCopula(theta, bkd)
    return FrankCopula(theta, bkd)


_FAMILIES = ["clayton", "frank"]
# Tails, both ends and inside.
_FIRST = [1e-300, 0.3, 0.0, 1.0, 0.7, 1.0 - 1e-12]
_SECOND = [0.4, 1e-20, 0.5, 0.0, 1.0, 0.2]


def _expected_slopes(family: str, u1: float, u2: float) -> List[float]:
    """(d log c, dh, du1) / dtheta at theta = 0, at (u1, u2), with
    v = u1 for the inverse."""
    if family == "clayton":
        l1, l2 = -math.log(u1), -math.log(u2)
        dh = -u1 * l1 * (1.0 - l2)
        return [(1.0 - l1) * (1.0 - l2), dh, -dh]
    dh = u1 * (1.0 - u1) * (1.0 - 2.0 * u2) / 2.0
    return [(1.0 - 2.0 * u1) * (1.0 - 2.0 * u2) / 2.0, dh, -dh]


class TestValuesAtZero:
    @pytest.mark.parametrize("family", _FAMILIES)
    def test_every_method_is_independence(
        self, bkd: Backend[Array], family: str
    ) -> None:
        """To rounding: Clayton forms u1 = exp(-l1 ...), so 1e-300 carries
        eps |log u1| (2.4e-14 measured)."""
        copula = _make(family, 0.0, bkd)
        first, second = bkd.asarray([_FIRST]), bkd.asarray([_SECOND])
        u = bkd.concatenate([first, second], axis=0)
        bkd.assert_allclose(copula.logpdf(u), bkd.zeros((1, 6)), atol=1e-15)
        bkd.assert_allclose(copula.h_function(first, second), first, rtol=2e-13)
        bkd.assert_allclose(copula.h_inverse(first, second), first, rtol=2e-13)

    @pytest.mark.parametrize(
        "family, theta", [("clayton", 1e-8), ("frank", 1e-8), ("frank", -1e-8)]
    )
    def test_continuous_at_zero(
        self, bkd: Backend[Array], family: str, theta: float
    ) -> None:
        """Just off 0 the values are theta times the expansion's slope,
        to the second-order term (theta l^2, below 1e-6 relative here)."""
        copula = _make(family, theta, bkd)
        u1, u2 = [0.2, 0.6, 0.9], [0.3, 0.5, 0.05]
        slopes = [_expected_slopes(family, a, b) for a, b in zip(u1, u2)]
        first, second = bkd.asarray([u1]), bkd.asarray([u2])
        log_c = copula.logpdf(bkd.concatenate([first, second], axis=0))
        bkd.assert_allclose(
            log_c, bkd.asarray([[theta * s[0] for s in slopes]]), rtol=1e-6
        )
        h = copula.h_function(first, second)
        bkd.assert_allclose(
            h - first, bkd.asarray([[theta * s[1] for s in slopes]]), rtol=1e-6
        )


def _with_theta(
    copula: _Copula[Array], fun: Callable[[], Array], bkd: AutodiffBackend[Array]
) -> Callable[[Array], Array]:
    def of_theta(theta: Array) -> Array:
        copula.hyp_list().set_active_values(theta)
        return bkd.flatten(fun())

    return of_theta


class TestDerivativesAtZero:
    """torch d/dtheta at theta = 0 against the expansions."""

    @pytest.mark.parametrize("family", _FAMILIES)
    def test_against_expansion(
        self, torch_bkd: AutodiffBackend[Array], family: str
    ) -> None:
        bkd = torch_bkd
        copula = _make(family, 0.0, bkd)
        u1 = [1e-20, 0.2, 0.6, 0.9]
        u2 = [0.3, 0.5, 1e-10, 0.95]
        first, second = bkd.asarray([u1]), bkd.asarray([u2])
        pair = bkd.concatenate([first, second], axis=0)
        zero = bkd.zeros((1,))
        slopes = [_expected_slopes(family, a, b) for a, b in zip(u1, u2)]
        for index, fun in enumerate(
            (
                lambda: copula.logpdf(pair),
                lambda: copula.h_function(first, second),
                lambda: copula.h_inverse(first, second),
            )
        ):
            derivative = bkd.flatten(bkd.jacobian(_with_theta(copula, fun, bkd), zero))
            # atol for Frank at u2 = 1/2, where the slope is exactly 0.
            bkd.assert_allclose(
                derivative,
                bkd.asarray([s[index] for s in slopes]),
                rtol=1e-12,
                atol=1e-15,
            )

    @pytest.mark.parametrize("family", _FAMILIES)
    def test_finite_at_ends(
        self, torch_bkd: AutodiffBackend[Array], family: str
    ) -> None:
        """Derivatives in theta and in u are finite at theta = 0 with
        points at 0 and 1."""
        bkd = torch_bkd
        copula = _make(family, 0.0, bkd)
        first, second = bkd.asarray([_FIRST]), bkd.asarray([_SECOND])

        def total(flat: Array) -> Array:
            a, b = bkd.reshape(flat[:6], (1, 6)), bkd.reshape(flat[6:], (1, 6))
            pair = bkd.concatenate([a, b], axis=0)
            return bkd.reshape(
                bkd.sum(copula.logpdf(pair))
                + bkd.sum(copula.h_function(a, b))
                + bkd.sum(copula.h_inverse(a, b)),
                (1,),
            )

        flat = bkd.concatenate([first, second], axis=1)[0]
        assert bool(bkd.all(bkd.isfinite(bkd.jacobian(total, flat))))
        in_theta = bkd.jacobian(
            _with_theta(copula, lambda: total(flat), bkd), bkd.zeros((1,))
        )
        assert bool(bkd.all(bkd.isfinite(in_theta)))


class TestFitFromIndependence:
    @pytest.mark.parametrize("family, theta_true", [("clayton", 2.0), ("frank", 5.0)])
    def test_moves_off_zero(
        self, torch_bkd: AutodiffBackend[Array], family: str, theta_true: float
    ) -> None:
        """Maximum likelihood started at theta = 0 on dependent samples
        moves off 0 (a zero gradient there would stop it at once) and
        lands near the generating theta (n = 2000)."""
        bkd = torch_bkd
        np.random.seed(3)
        samples = _make(family, theta_true, bkd).sample(2000)
        copula = _make(family, 0.0, bkd)
        lower, upper = (0.0, 100.0) if family == "clayton" else (-50.0, 50.0)

        def negative_loglike(theta: Array) -> Array:
            copula.hyp_list().set_active_values(theta)
            return bkd.reshape(-bkd.sum(copula.logpdf(samples)), (1,))

        def value_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            theta = bkd.asarray(x)
            value = bkd.to_float(negative_loglike(theta)[0])
            grad = bkd.to_numpy(bkd.jacobian(negative_loglike, theta))[0]
            return value, grad

        first_grad = value_and_grad(np.zeros(1))[1]
        assert abs(first_grad[0]) > 1.0
        result = optimize.minimize(
            value_and_grad,
            np.zeros(1),
            jac=True,
            method="L-BFGS-B",
            bounds=[(lower, upper)],
        )
        assert abs(result.x[0] - theta_true) < 0.15 * theta_true
