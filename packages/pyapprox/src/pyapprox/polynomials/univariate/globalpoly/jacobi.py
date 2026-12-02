"""Jacobi polynomial family: Jacobi, Legendre, Chebyshev.

These polynomials are orthonormal on [-1, 1] with weight function:
    w(x) = (1-x)^alpha * (1+x)^beta

Special cases:
    - Legendre: alpha=beta=0 (uniform weight)
    - Chebyshev 1st kind: alpha=beta=-0.5
    - Chebyshev 2nd kind: alpha=beta=0.5
"""

import math
from typing import Generic, Optional, Tuple

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    extend_recurrence_rows,
)
from pyapprox.util.backends.protocols import Array, Backend


def _jacobi_log_mass(alpha: Array, beta: Array, bkd: Backend[Array]) -> Array:
    """Log of the integral of (1-x)^alpha (1+x)^beta over [-1, 1]."""
    return (
        (alpha + beta + 1.0) * math.log(2.0)
        + bkd.gammaln(alpha + 1.0)
        + bkd.gammaln(beta + 1.0)
        - bkd.gammaln(alpha + beta + 2.0)
    )


def jacobi_recurrence(
    ncoefs: int,
    alpha: Array,
    beta: Array,
    probability: bool,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``ncoefs - 1`` of the Jacobi recurrence.

    Jacobi polynomials are orthonormal w.r.t. the weight function:
        w(x) = (1-x)^alpha * (1+x)^beta  on [-1, 1]

    For Beta(a,b) distribution on [0,1], use alpha=b-1, beta=a-1.

    Parameters
    ----------
    ncoefs : int
        Number of coefficients to compute.
    alpha : Array
        First Jacobi parameter (0-d). Its gradient flows through the rows.
    beta : Array
        Second Jacobi parameter (0-d). Its gradient flows through the rows.
    probability : bool
        If True, normalize for probability measure (set b[0] = 1.0).
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (ncoefs - start, 2), or (0, 2) if
        ``start >= ncoefs``.

    Notes
    -----
    For ncoefs=1:
        - a[0] = (beta - alpha) / (alpha + beta + 2) is the 1-point quadrature node
        - b[0] = 1 (probability) or integral of weight function (physics measure)

    For Legendre (alpha=beta=0): a[0]=0, b[0]=1, so 1-pt quad is x=0, w=1.
    """
    if start >= ncoefs:
        return bkd.zeros((0, 2))

    def _entry(value: Array) -> Array:
        return bkd.reshape(value, (1,))

    beta2_minus_alpha2 = beta**2.0 - alpha**2.0
    a_parts = []
    b_parts = []

    if start == 0:
        a_parts.append(_entry((beta - alpha) / (alpha + beta + 2.0)))
        if probability:
            b_parts.append(bkd.ones((1,)))
        else:
            b_parts.append(_entry(bkd.exp(0.5 * _jacobi_log_mass(alpha, beta, bkd))))

    if start <= 1 < ncoefs:
        a_parts.append(
            _entry(beta2_minus_alpha2 / ((2.0 + alpha + beta) * (4.0 + alpha + beta)))
        )
        b_parts.append(
            _entry(
                bkd.sqrt(
                    4.0
                    * (alpha + 1.0)
                    * (beta + 1.0)
                    / ((alpha + beta + 2.0) ** 2 * (alpha + beta + 3.0))
                )
            )
        )

    first_general = max(2, start)
    if ncoefs > first_general:
        inds = bkd.arange(first_general, ncoefs, dtype=bkd.real_dtype())
        a_parts.append(
            beta2_minus_alpha2
            / ((2.0 * inds + alpha + beta) * (2 * inds + alpha + beta + 2.0))
        )
        b_parts.append(
            bkd.sqrt(
                4
                * inds
                * (inds + alpha)
                * (inds + beta)
                * (inds + alpha + beta)
                / (
                    (2.0 * inds + alpha + beta) ** 2
                    * (2.0 * inds + alpha + beta + 1.0)
                    * (2.0 * inds + alpha + beta - 1)
                )
            )
        )

    return bkd.stack([bkd.concatenate(a_parts), bkd.concatenate(b_parts)], axis=1)


class JacobiRecurrence(Generic[Array]):
    """Recurrence of the Jacobi polynomials on [-1, 1].

    Weight function: w(x) = (1-x)^alpha * (1+x)^beta.

    Parameters
    ----------
    alpha : Array
        First Jacobi parameter (0-d, > -1). For Beta(a,b) distribution,
        use alpha=b-1. Its gradient flows through the rows.
    beta : Array
        Second Jacobi parameter (0-d, > -1). For Beta(a,b) distribution,
        use beta=a-1. Its gradient flows through the rows.
    bkd : Backend[Array]
        Computational backend.
    probability : bool, optional
        If True (default), normalize the weight to a probability measure.
    """

    def __init__(
        self,
        alpha: Array,
        beta: Array,
        bkd: Backend[Array],
        probability: bool = True,
    ) -> None:
        if bkd.to_float(alpha) <= -1 or bkd.to_float(beta) <= -1:
            raise ValueError(
                f"alpha and beta must be > -1, got alpha={bkd.to_float(alpha)}, "
                f"beta={bkd.to_float(beta)}"
            )
        self._alpha = alpha
        self._beta = beta
        self._bkd = bkd
        self._probability = probability

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def alpha(self) -> Array:
        """Return the first Jacobi parameter (0-d)."""
        return self._alpha

    def beta(self) -> Array:
        """Return the second Jacobi parameter (0-d)."""
        return self._beta

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return jacobi_recurrence(
            nterms,
            alpha=self._alpha,
            beta=self._beta,
            probability=self._probability,
            bkd=self._bkd,
            start=start,
        )

    def __repr__(self) -> str:
        return (
            f"JacobiRecurrence(alpha={self._bkd.to_float(self._alpha)}, "
            f"beta={self._bkd.to_float(self._beta)}, "
            f"probability={self._probability})"
        )


class JacobiPolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Jacobi polynomials orthonormal on [-1, 1].

    Weight function: w(x) = (1-x)^alpha * (1+x)^beta

    Parameters
    ----------
    alpha : float
        First Jacobi parameter. For Beta(a,b) distribution, use alpha=b-1.
    beta : float
        Second Jacobi parameter. For Beta(a,b) distribution, use beta=a-1.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, alpha: float, beta: float, bkd: Backend[Array]) -> None:
        self._jacobi_recurrence = JacobiRecurrence(
            bkd.asarray(alpha), bkd.asarray(beta), bkd
        )
        super().__init__(self._jacobi_recurrence)

    def gauss_lobatto_quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Compute Gauss-Lobatto quadrature rule.

        Gauss-Lobatto quadrature includes the endpoints [-1, 1].

        Parameters
        ----------
        npoints : int
            Number of quadrature points (must be >= 3).

        Returns
        -------
        points : Array
            Quadrature points. Shape: (1, npoints)
        weights : Array
            Quadrature weights. Shape: (npoints, 1)
        """
        if npoints == 1:
            return self.gauss_quadrature_rule(npoints)
        if npoints < 3:
            raise ValueError("Gauss-Lobatto requires at least 3 points")
        if npoints > self.nterms():
            raise ValueError(
                f"npoints={npoints} > nterms={self.nterms()}. "
                "Call set_nterms with a larger value first."
            )

        N = npoints - 2
        bkd = self._bkd
        alpha = self._jacobi_recurrence.alpha()
        beta = self._jacobi_recurrence.beta()
        rcoefs = self.recursion_coefficients()[:npoints]

        # b_0 is the square root of the unnormalized weight's mass, so the
        # weights integrate (1-x)^alpha (1+x)^beta; the last row is
        # replaced so the rule includes both endpoints
        first_b = bkd.exp(0.5 * _jacobi_log_mass(alpha, beta, bkd))
        last_a = (alpha - beta) / (2 * N + alpha + beta + 2)
        last_b = bkd.sqrt(
            4
            * (N + alpha + 1)
            * (N + beta + 1)
            * (N + alpha + beta + 1)
            / ((2 * N + alpha + beta + 1) * (2 * N + alpha + beta + 2) ** 2)
        )
        a_col = bkd.concatenate([rcoefs[:-1, 0], bkd.reshape(last_a, (1,))])
        b_col = bkd.concatenate(
            [
                bkd.reshape(first_b, (1,)),
                rcoefs[1:-1, 1],
                bkd.reshape(last_b, (1,)),
            ]
        )
        return self._gauss_quadrature_from_rcoefs(
            npoints, bkd.stack([a_col, b_col], axis=1)
        )


class LegendrePolynomial1D(JacobiPolynomial1D[Array], Generic[Array]):
    """Legendre polynomials orthonormal on [-1, 1].

    Legendre polynomials are Jacobi polynomials with alpha=beta=0,
    corresponding to uniform weight on [-1, 1].

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        super().__init__(0.0, 0.0, bkd)


class Chebyshev1stKindPolynomial1D(JacobiPolynomial1D[Array], Generic[Array]):
    """Chebyshev polynomials of the first kind.

    Orthogonal w.r.t. weight w(x) = 1/sqrt(1-x^2) on [-1, 1].
    These are Jacobi polynomials with alpha=beta=-0.5.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        super().__init__(-0.5, -0.5, bkd)

    def __call__(self, samples: Array) -> Array:
        """Evaluate Chebyshev polynomials.

        Note: Applies scaling factor to match standard normalization.
        """
        return self._scale_higher_terms(super().__call__(samples))

    def _scale_higher_terms(self, values: Array) -> Array:
        """Divide every column but the constant term's by sqrt(2)."""
        return self._bkd.hstack([values[:, :1], values[:, 1:] / 2**0.5])

    def jacobian_batch(self, samples: Array) -> Array:
        """Evaluate first derivatives of Chebyshev polynomials.

        Note: Applies same scaling factor as evaluation.

        Parameters
        ----------
        samples : Array
            Sample points. Shape: (1, nsamples). Must be 2D.

        Returns
        -------
        Array
            First derivatives. Shape: (nsamples, nterms)
        """
        return self._scale_higher_terms(super().jacobian_batch(samples))

    def hessian_batch(self, samples: Array) -> Array:
        """Evaluate second derivatives of Chebyshev polynomials.

        Note: Applies same scaling factor as evaluation.

        Parameters
        ----------
        samples : Array
            Sample points. Shape: (1, nsamples). Must be 2D.

        Returns
        -------
        Array
            Second derivatives. Shape: (nsamples, nterms)
        """
        return self._scale_higher_terms(super().hessian_batch(samples))

    def gauss_quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Compute Gauss-Chebyshev quadrature.

        Note: Weights include factor of pi for the Chebyshev weight function.
        """
        quad_x, quad_w = super().gauss_quadrature_rule(npoints)
        return quad_x, quad_w * math.pi


class Chebyshev2ndKindPolynomial1D(JacobiPolynomial1D[Array], Generic[Array]):
    """Chebyshev polynomials of the second kind.

    Orthogonal w.r.t. weight w(x) = sqrt(1-x^2) on [-1, 1].
    These are Jacobi polynomials with alpha=beta=0.5.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        super().__init__(0.5, 0.5, bkd)

    def gauss_quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Compute Gauss-Chebyshev quadrature of the second kind.

        Note: Weights include factor of pi/2.
        """
        quad_x, quad_w = super().gauss_quadrature_rule(npoints)
        return quad_x, quad_w * math.pi / 2
