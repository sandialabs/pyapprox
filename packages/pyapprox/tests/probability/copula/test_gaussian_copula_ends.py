"""Gaussian copulas in the tails and at the ends of the unit interval.

References are mpmath values at 320 digits (rho = 0.6) of the closed
forms with ``z = Phi^{-1}(u)`` evaluated at the float arguments.
"""

import math

import pytest

from pyapprox.probability.copula.bivariate.gaussian import (
    BivariateGaussianCopula,
)
from pyapprox.probability.copula.correlation.cholesky import (
    CholeskyCorrelationParameterization,
)
from pyapprox.probability.copula.gaussian import GaussianCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

_INF = math.inf


def _bivariate_as_multivariate(
    rho: float, bkd: Backend[Array]
) -> GaussianCopula[Array]:
    return GaussianCopula(
        CholeskyCorrelationParameterization(bkd.asarray([rho]), 2, bkd), bkd
    )


class TestTails:
    """Values in the far tails against mpmath."""

    def test_logpdf(self, bkd: Backend[Array]) -> None:
        copula = BivariateGaussianCopula(0.6, bkd)
        u = bkd.asarray([[1e-20, 1e-300, 1.0 - 1e-12, 0.3], [0.3, 1e-300, 0.5, 0.7]])
        expected = bkd.asarray(
            [
                [
                    -19.429299629071455531,
                    514.90589763161755846,
                    -13.69423316083294847,
                    -0.18935029527847423463,
                ]
            ]
        )
        bkd.assert_allclose(copula.logpdf(u), expected, rtol=1e-12)
        bkd.assert_allclose(
            _bivariate_as_multivariate(0.6, bkd).logpdf(u), expected, rtol=1e-12
        )

    def test_h_function(self, bkd: Backend[Array]) -> None:
        copula = BivariateGaussianCopula(0.6, bkd)
        u1 = bkd.asarray([[1e-20, 0.3, 0.5]])
        u2 = bkd.asarray([[0.3, 1e-20, 1.0 - 1e-12]])
        expected = bkd.asarray(
            [
                [
                    2.4247632477533680279e-29,
                    0.99999999984254465226,
                    6.6065601813297837469e-8,
                ]
            ]
        )
        bkd.assert_allclose(copula.h_function(u1, u2), expected, rtol=1e-11)

    def test_h_inverse(self, bkd: Backend[Array]) -> None:
        copula = BivariateGaussianCopula(0.6, bkd)
        v = bkd.asarray([[1e-20, 0.3, 0.5]])
        u2 = bkd.asarray([[0.3, 1e-20, 1.0 - 1e-12]])
        expected = bkd.asarray(
            [
                [
                    5.6141164594186788263e-15,
                    1.1369478351103096486e-9,
                    0.99998782233208399057,
                ]
            ]
        )
        u1 = copula.h_inverse(v, u2)
        bkd.assert_allclose(u1, expected, rtol=1e-11)
        bkd.assert_allclose(copula.h_function(u1, u2), v, rtol=1e-10)


class TestEnds:
    """One-sided limits where arguments are exactly 0 or 1."""

    @pytest.mark.parametrize(
        "rho, expected",
        [
            # edges (one coordinate at an end) then the four corners
            (0.6, [-_INF, -_INF, -_INF, -_INF, _INF, -_INF, -_INF, _INF]),
            (-0.6, [-_INF, -_INF, -_INF, -_INF, -_INF, _INF, _INF, -_INF]),
            (0.0, [0.0] * 8),
        ],
    )
    def test_logpdf(
        self, bkd: Backend[Array], rho: float, expected: list[float]
    ) -> None:
        u = bkd.asarray(
            [
                [0.0, 1.0, 0.3, 0.3, 0.0, 0.0, 1.0, 1.0],
                [0.3, 0.3, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            ]
        )
        target = bkd.asarray([expected])
        bkd.assert_allclose(
            BivariateGaussianCopula(rho, bkd).logpdf(u), target, rtol=0.0
        )
        bkd.assert_allclose(
            _bivariate_as_multivariate(rho, bkd).logpdf(u), target, rtol=0.0
        )

    def test_logpdf_independent_coordinates(self, bkd: Backend[Array]) -> None:
        """With Sigma = I every point, ends included, has log c = 0."""
        copula = GaussianCopula(
            CholeskyCorrelationParameterization(bkd.zeros((3,)), 3, bkd), bkd
        )
        u = bkd.asarray([[0.0, 1.0, 0.2], [0.5, 0.0, 1.0], [1.0, 1.0, 0.7]])
        bkd.assert_allclose(copula.logpdf(u), bkd.zeros((1, 3)), atol=0.0)

    @pytest.mark.parametrize(
        "rho, expected",
        [
            (0.6, [0.0, 1.0, 1.0, 0.0]),
            (-0.6, [0.0, 1.0, 0.0, 1.0]),
            (0.0, [0.0, 1.0, 0.3, 0.3]),
        ],
    )
    def test_h_function(
        self, bkd: Backend[Array], rho: float, expected: list[float]
    ) -> None:
        copula = BivariateGaussianCopula(rho, bkd)
        u1 = bkd.asarray([[0.0, 1.0, 0.3, 0.3]])
        u2 = bkd.asarray([[0.3, 0.3, 0.0, 1.0]])
        bkd.assert_allclose(
            copula.h_function(u1, u2), bkd.asarray([expected]), rtol=1e-15
        )

    @pytest.mark.parametrize(
        "rho, expected",
        [
            (0.6, [0.0, 1.0, 0.0, 1.0]),
            (-0.6, [0.0, 1.0, 1.0, 0.0]),
            (0.0, [0.0, 1.0, 0.3, 0.3]),
        ],
    )
    def test_h_inverse(
        self, bkd: Backend[Array], rho: float, expected: list[float]
    ) -> None:
        copula = BivariateGaussianCopula(rho, bkd)
        v = bkd.asarray([[0.0, 1.0, 0.3, 0.3]])
        u2 = bkd.asarray([[0.3, 0.3, 0.0, 1.0]])
        bkd.assert_allclose(
            copula.h_inverse(v, u2), bkd.asarray([expected]), rtol=1e-15
        )


class TestGradients:
    """The computation graph survives, and the ends send no NaN into it."""

    def test_logpdf_in_u(self, torch_bkd: AutodiffBackend[Array]) -> None:
        """Autodiff d log c / du equals the closed form inside; 0 at the ends."""
        bkd = torch_bkd
        rho = 0.6
        copula = BivariateGaussianCopula(rho, bkd)
        u = bkd.asarray([[1e-20, 0.3, 1.0 - 1e-9, 0.0, 1.0], [0.3, 0.7, 0.5, 0.4, 1.0]])
        nsamples = u.shape[1]

        def total(flat: Array) -> Array:
            return bkd.reshape(
                bkd.sum(copula.logpdf(bkd.reshape(flat, (2, nsamples)))), (1,)
            )

        grad = bkd.reshape(bkd.jacobian(total, bkd.flatten(u)), (2, nsamples))
        assert bool(bkd.all(bkd.isfinite(grad)))

        inside = u[:, :3]
        z = bkd.ndtri(inside)
        z1, z2 = z[0:1], z[1:2]
        log_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
        dq_dz = bkd.concatenate(
            [rho * rho * z1 - rho * z2, rho * rho * z2 - rho * z1], axis=0
        ) / (1.0 - rho * rho)
        expected = -dq_dz * bkd.exp(-log_phi)
        bkd.assert_allclose(grad[:, :3], expected, rtol=1e-12)
        bkd.assert_allclose(grad[:, 3:], bkd.zeros((2, 2)), atol=0.0)

    def test_h_inverse_in_v(self, torch_bkd: AutodiffBackend[Array]) -> None:
        """d h_inverse / dv = 1 / (d h / du1) at the inverse, in the tails."""
        bkd = torch_bkd
        copula = BivariateGaussianCopula(0.6, bkd)
        v = bkd.asarray([[1e-20, 0.3, 1.0 - 1e-9]])
        u2 = bkd.asarray([[0.3, 1e-20, 0.5]])

        def inverse(flat: Array) -> Array:
            return bkd.flatten(copula.h_inverse(bkd.reshape(flat, (1, 3)), u2))

        def forward(flat: Array) -> Array:
            return bkd.flatten(copula.h_function(bkd.reshape(flat, (1, 3)), u2))

        u1 = copula.h_inverse(v, u2)
        d_inverse = bkd.diag(bkd.jacobian(inverse, bkd.flatten(v)))
        d_forward = bkd.diag(bkd.jacobian(forward, bkd.flatten(u1)))
        bkd.assert_allclose(d_inverse * d_forward, bkd.ones((3,)), rtol=1e-10)
