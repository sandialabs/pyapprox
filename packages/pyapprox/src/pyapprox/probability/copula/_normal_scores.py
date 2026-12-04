"""Normal scores of copula arguments and the Gaussian copula log-density.

A Gaussian copula works with the normal scores ``z = Phi^{-1}(u)``, which
are infinite where ``u`` is 0 or 1. These functions keep the ends out of
every quantile and quadratic form, so no NaN or infinity enters the
gradient of any other point, and return the one-sided limits there.
"""

import math
from typing import Callable, Tuple

from pyapprox.util.backends.protocols import Array, Backend


def normal_scores(bkd: Backend[Array], u: Array) -> Tuple[Array, Array]:
    """Split ``u`` into finite normal scores and the direction of its ends.

    Returns ``(z, end)``: ``z = Phi^{-1}(u)`` where ``0 < u < 1`` and 0
    elsewhere; ``end`` is -1 where ``u <= 0``, +1 where ``u >= 1`` and 0
    inside, so ``Phi^{-1}(u)`` is the limit of ``z + t * end`` as
    ``t -> inf``.
    """
    zeros = bkd.zeros_like(u)
    end = bkd.where(u <= 0.0, -1.0, bkd.where(u >= 1.0, 1.0, zeros))
    inside = bkd.equal(end, 0.0)
    z = bkd.where(inside, bkd.ndtri(bkd.where(inside, u, 0.5)), zeros)
    return z, end


def gaussian_copula_logpdf(
    bkd: Backend[Array],
    quad_form: Callable[[Array], Array],
    log_det: Array,
    u: Array,
) -> Array:
    """``-log|Sigma|/2 - quad_form(z)/2`` with ``z = Phi^{-1}(u)``.

    ``quad_form(z)`` is ``z^T (Sigma^{-1} - I) z`` per column of ``z``.
    Where some coordinates of a column are 0 or 1 the density has no
    limit in general (at a corner it depends on the path), so the value
    there is the limit along the ray ``z + t * end`` on which the
    infinite scores grow at equal rates. The quadratic form along it is
    ``Q(z) + t B + t^2 L`` with ``L = Q(end)`` and
    ``B = Q(z + end) - Q(z) - L``: the limit is ``-inf`` for ``L > 0``,
    ``+inf`` for ``L < 0``; for ``L = 0`` it is set the same way by
    ``B``, and is the finite value of the finite coordinates when ``B``
    is 0 too (as at independence). On an edge of the bivariate copula
    (one coordinate at an end) this is the limit from every direction.

    ``L`` and ``B`` count as zero within rounding: ``quad_form`` is a
    difference of two quadratic forms, ``x^T Sigma^{-1} x - x^T x``, so
    its rounding error is about ``eps (Q(x) + 2 x^T x)``, which vanishes
    only when ``Q`` is computed exactly; a sign decided inside that band
    would be noise (at Sigma = I it would send the limit to +-inf).
    """
    z, end = normal_scores(bkd, u)
    tol = 8.0 * u.shape[0] * bkd.eps()

    def scale(x: Array, q: Array) -> Array:
        return q + 2.0 * bkd.sum(x * x, axis=0)

    q_z = quad_form(z)
    finite = -0.5 * log_det - 0.5 * q_z
    lead = quad_form(end)
    q_sum = quad_form(z + end)
    cross = q_sum - q_z - lead
    lead_tol = tol * scale(end, lead)
    cross_tol = tol * (scale(z + end, q_sum) + scale(z, q_z) + scale(end, lead))
    along_ray = bkd.where(
        lead > lead_tol,
        -math.inf,
        bkd.where(
            lead < -lead_tol,
            math.inf,
            bkd.where(
                cross > cross_tol,
                -math.inf,
                bkd.where(cross < -cross_tol, math.inf, finite),
            ),
        ),
    )
    at_end = bkd.sum(bkd.abs(end), axis=0) > 0.0
    return bkd.where(at_end, along_ray, finite)
