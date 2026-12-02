"""Tests for the Gauss rules built from recursion coefficients.

The Gauss-Lobatto rule is computed from the recursion rows and the two
endpoints alone, so it is checked against the closed-form Legendre
Lobatto rule, against exactness for a non-symmetric Jacobi weight, and
on a numerically computed polynomial.
"""

import math
from typing import Callable

import numpy as np
import pytest
from numpy.polynomial import legendre

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    ContinuousNumericOrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    JacobiPolynomial1D,
    JacobiRecurrence,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    gauss_lobatto_rule,
    gauss_quadrature_from_recurrence,
)
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.probability.univariate import BetaMarginal
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


def _legendre_rows(bkd: Backend[Array], nterms: int) -> Array:
    poly = LegendrePolynomial1D(bkd)
    poly.set_nterms(nterms)
    return poly.recursion_coefficients()


def _central_differences(
    fun: Callable[[Array], Array], params: Array, bkd: Backend[Array]
) -> Array:
    """Central finite-difference Jacobian of ``fun`` at 1-D ``params``."""
    step = 1e-6
    columns = []
    for ii in range(params.shape[0]):
        unit = bkd.asarray([1.0 if jj == ii else 0.0 for jj in range(params.shape[0])])
        columns.append(
            (fun(params + step * unit) - fun(params - step * unit)) / (2.0 * step)
        )
    return bkd.stack(columns, axis=1)


class TestGaussLobattoRule:
    def test_three_point_legendre(self, bkd: Backend[Array]) -> None:
        points, weights = gauss_lobatto_rule(_legendre_rows(bkd, 3), 3, -1.0, 1.0, bkd)
        bkd.assert_allclose(points, bkd.asarray([[-1.0, 0.0, 1.0]]), atol=1e-14)
        bkd.assert_allclose(
            weights, bkd.asarray([[1.0 / 6.0], [2.0 / 3.0], [1.0 / 6.0]]), rtol=1e-13
        )

    @pytest.mark.parametrize("npoints", [4, 7, 12])
    def test_legendre_matches_closed_form(
        self, bkd: Backend[Array], npoints: int
    ) -> None:
        # Interior nodes are the roots of P'_{n-1}; the weights for the
        # uniform probability measure are 1 / (n (n - 1) P_{n-1}(x)^2).
        p_last = legendre.Legendre.basis(npoints - 1)
        nodes = np.concatenate([[-1.0], np.sort(p_last.deriv().roots()), [1.0]])
        expected_weights = 1.0 / (npoints * (npoints - 1) * p_last(nodes) ** 2)
        points, weights = gauss_lobatto_rule(
            _legendre_rows(bkd, npoints), npoints, -1.0, 1.0, bkd
        )
        bkd.assert_allclose(points, bkd.asarray(nodes[None, :]), atol=1e-13)
        bkd.assert_allclose(weights, bkd.asarray(expected_weights[:, None]), rtol=1e-12)

    def test_nonsymmetric_jacobi_is_exact_to_degree_2n_minus_3(
        self, bkd: Backend[Array]
    ) -> None:
        npoints = 6
        poly = JacobiPolynomial1D(1.0, 2.0, bkd)
        poly.set_nterms(npoints)
        points, weights = poly.gauss_lobatto_quadrature_rule(npoints)
        bkd.assert_allclose(points[0, 0], bkd.asarray(-1.0), atol=1e-14)
        bkd.assert_allclose(points[0, -1], bkd.asarray(1.0), atol=1e-14)
        gauss_points, gauss_weights = poly.gauss_quadrature_rule(npoints)
        degrees = bkd.arange(2 * npoints - 2, dtype=bkd.real_dtype())[:, None]
        bkd.assert_allclose(
            (points**degrees) @ weights,
            (gauss_points**degrees) @ gauss_weights,
            rtol=1e-12,
            atol=1e-14,
        )

    def test_weights_follow_the_recurrence_mass(self, bkd: Backend[Array]) -> None:
        # (1 - x)^1 (1 + x)^2 has mass 2^4 * 1! * 2! / 4! = 4 / 3
        unnormalized = OrthonormalPolynomial1D(
            JacobiRecurrence(bkd.asarray(1.0), bkd.asarray(2.0), bkd, False)
        )
        unnormalized.set_nterms(5)
        _, weights = gauss_lobatto_rule(
            unnormalized.recursion_coefficients(), 5, -1.0, 1.0, bkd
        )
        bkd.assert_allclose(
            bkd.sum(weights, axis=0), bkd.asarray([4.0 / 3.0]), rtol=1e-13
        )

    def test_numeric_beta_polynomial_matches_jacobi(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        # Beta(2, 3) on [0, 1] is the Jacobi weight with alpha = 2, beta = 1
        bkd = numpy_bkd
        numeric = ContinuousNumericOrthonormalPolynomial1D(
            AffineImageMeasure(
                BetaMarginal(2.0, 3.0, bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
            ),
            bkd,
        )
        numeric.set_nterms(7)
        jacobi = JacobiPolynomial1D(2.0, 1.0, bkd)
        jacobi.set_nterms(7)
        for computed, expected in zip(
            gauss_lobatto_rule(numeric.recursion_coefficients(), 7, -1.0, 1.0, bkd),
            jacobi.gauss_lobatto_quadrature_rule(7),
        ):
            bkd.assert_allclose(computed, expected, rtol=1e-10, atol=1e-12)

    def test_rule_is_differentiable_in_jacobi_alpha(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd

        def rule(params: Array) -> Array:
            poly = OrthonormalPolynomial1D(
                JacobiRecurrence(params[0], bkd.asarray(1.0), bkd)
            )
            poly.set_nterms(5)
            points, weights = gauss_lobatto_rule(
                poly.recursion_coefficients(), 5, -1.0, 1.0, bkd
            )
            return bkd.concatenate([points[0], weights[:, 0]])

        params = bkd.asarray([0.5])
        bkd.assert_allclose(
            bkd.jacobian(rule, params),
            _central_differences(rule, params, bkd),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_two_points_are_the_endpoints(self, bkd: Backend[Array]) -> None:
        points, weights = gauss_lobatto_rule(_legendre_rows(bkd, 1), 2, -1.0, 1.0, bkd)
        bkd.assert_allclose(points, bkd.asarray([[-1.0, 1.0]]), atol=1e-14)
        bkd.assert_allclose(weights, bkd.asarray([[0.5], [0.5]]), rtol=1e-14)

    def test_endpoints_inside_support_raise(self, bkd: Backend[Array]) -> None:
        # The 4-point Legendre Gauss nodes are about +-0.34 and +-0.86, so
        # [-0.1, 0.1] bounds none of them.
        with pytest.raises(ValueError, match="does not bound"):
            gauss_lobatto_rule(_legendre_rows(bkd, 5), 5, -0.1, 0.1, bkd)

    @pytest.mark.parametrize(
        "npoints, nrows, lower, upper, match",
        [
            (1, 4, -1.0, 1.0, "at least 2"),
            (5, 3, -1.0, 1.0, "need 4 recursion rows"),
            (4, 4, 1.0, -1.0, "lower < upper"),
        ],
    )
    def test_invalid_arguments_raise(
        self,
        numpy_bkd: Backend[Array],
        npoints: int,
        nrows: int,
        lower: float,
        upper: float,
        match: str,
    ) -> None:
        rows = _legendre_rows(numpy_bkd, nrows)
        with pytest.raises(ValueError, match=match):
            gauss_lobatto_rule(rows, npoints, lower, upper, numpy_bkd)

    def test_jacobi_method_keeps_its_point_guards(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        poly = LegendrePolynomial1D(numpy_bkd)
        poly.set_nterms(4)
        with pytest.raises(ValueError, match="at least 3"):
            poly.gauss_lobatto_quadrature_rule(2)
        with pytest.raises(ValueError, match="nterms"):
            poly.gauss_lobatto_quadrature_rule(5)
        points, _ = poly.gauss_lobatto_quadrature_rule(1)
        numpy_bkd.assert_allclose(points, numpy_bkd.asarray([[0.0]]), atol=1e-15)


class TestGaussQuadratureFromRecurrence:
    def test_three_point_legendre(self, bkd: Backend[Array]) -> None:
        points, weights = gauss_quadrature_from_recurrence(
            _legendre_rows(bkd, 3), 3, bkd
        )
        node = math.sqrt(3.0 / 5.0)
        bkd.assert_allclose(points, bkd.asarray([[-node, 0.0, node]]), atol=1e-14)
        bkd.assert_allclose(
            weights, bkd.asarray([[5.0 / 18.0], [8.0 / 18.0], [5.0 / 18.0]]), rtol=1e-13
        )

    def test_too_few_rows_raise(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="need 4 recursion rows"):
            gauss_quadrature_from_recurrence(_legendre_rows(numpy_bkd, 3), 4, numpy_bkd)
