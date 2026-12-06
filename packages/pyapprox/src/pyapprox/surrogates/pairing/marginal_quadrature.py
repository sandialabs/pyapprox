"""Gauss quadrature for expectations under marginal distributions.

Pairs each marginal with its orthonormal polynomial
(:mod:`pyapprox.surrogates.pairing.marginal_bases`) and maps that
polynomial's Gauss rule onto the marginal's domain. Weights sum to 1
(probability measure).

:mod:`pyapprox.quadrature` takes 1-D rules and never a marginal; these
helpers build those rules for the marginals the library provides, for
computing expectations E[f(X)] (:func:`cubature_for_marginals`) and for
integrating out input variables of a function
(:func:`marginal_subset_rules`, for ``FunctionMarginalizer``).
"""

from typing import Optional, Sequence, Tuple

from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.quadrature.subset_rules import TensorProductRule, TensorProductSubsetRules
from pyapprox.surrogates.pairing.marginal_bases import (
    MarginalPairingProtocol,
    _checked_pairing,
    create_basis_1d,
)
from pyapprox.util.backends.protocols import Array, Backend


def gauss_rule_for_marginal(
    marginal: MarginalProtocol[Array],
    npoints: int,
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> Tuple[Array, Array]:
    """Create a Gauss quadrature rule for a marginal distribution.

    Returns quadrature points in the marginal's physical domain and
    probability-measure weights (summing to 1), for computing
    expectations E[f(X)]: the Gauss rule of the marginal's
    :func:`~pyapprox.surrogates.pairing.marginal_bases.create_basis_1d`
    basis, whose polynomial and map come from ``pairing``.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    npoints : int
        Number of quadrature points.
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial and map. Default: ``DefaultPairing``.

    Returns
    -------
    points : Array
        Quadrature points in physical domain. Shape: (1, npoints)
    weights : Array
        Probability-measure weights summing to 1. Shape: (npoints, 1)

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If ``npoints`` is not positive.
    """
    if npoints < 1:
        raise ValueError(f"npoints must be positive, got {npoints}")
    basis = create_basis_1d(marginal, bkd, pairing)
    basis.set_nterms(npoints)
    return basis.gauss_quadrature_rule(npoints)


def _gauss_rule_1d(
    marginal: MarginalProtocol[Array],
    npoints: int,
    bkd: Backend[Array],
    pairing: MarginalPairingProtocol[Array],
) -> Tuple[Array, Array]:
    """Return a marginal's Gauss rule as points (1, n) and weights (n,)."""
    points, weights = gauss_rule_for_marginal(marginal, npoints, bkd, pairing)
    return points, bkd.flatten(weights)


def cubature_for_marginals(
    marginals: Sequence[MarginalProtocol[Array]],
    npoints_1d: Sequence[int],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> Tuple[Array, Array]:
    """Return a tensor Gauss cubature for independent marginals.

    Each marginal is paired with its orthonormal polynomial by
    ``pairing`` (default
    :class:`~pyapprox.surrogates.pairing.marginal_bases.DefaultPairing`),
    and factor i is that polynomial's ``npoints_1d[i]``-point Gauss rule
    mapped onto the marginal's domain. The tensor product of the factors
    integrates against the product of the marginals:
    ``quadrature_sum(f(points), weights, bkd)`` is E[f(X)].

    Parameters
    ----------
    marginals : Sequence[MarginalProtocol[Array]]
        One marginal per variable.
    npoints_1d : Sequence[int]
        Number of Gauss points per variable.
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses each polynomial and map. Default: ``DefaultPairing``.

    Returns
    -------
    points : Array
        Points in the marginals' domains, varying fastest in the last
        variable. Shape: (nvars, prod(npoints_1d))
    weights : Array
        Probability weights summing to 1. Shape: (prod(npoints_1d),)

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If ``marginals`` and ``npoints_1d`` differ in length, or a marginal
        has no polynomial (see ``polynomial_for_marginal``).
    """
    if len(marginals) != len(npoints_1d):
        raise ValueError(
            f"marginals and npoints_1d must have the same length, "
            f"got {len(marginals)} and {len(npoints_1d)}"
        )
    checked = _checked_pairing(pairing)
    return TensorProductRule(
        [
            _gauss_rule_1d(marginal, npoints, bkd, checked)
            for marginal, npoints in zip(marginals, npoints_1d)
        ],
        bkd,
    )()


def marginal_subset_rules(
    marginals: Sequence[MarginalProtocol[Array]],
    npoints_1d: Sequence[int],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> TensorProductSubsetRules[Array]:
    """Return subset rules for the product of independent marginals.

    Factor i is the Gauss rule of ``marginals[i]`` with ``npoints_1d[i]``
    points and the same ``pairing``, as in :func:`cubature_for_marginals`, so the
    rule for any subset integrates against the product of those
    marginals (weights sum to 1). Use it to integrate out input
    variables of a function, e.g. for main effects in sensitivity
    analysis.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If ``marginals`` and ``npoints_1d`` differ in length.
    """
    if len(marginals) != len(npoints_1d):
        raise ValueError(
            f"marginals and npoints_1d must have the same length, "
            f"got {len(marginals)} and {len(npoints_1d)}"
        )
    checked = _checked_pairing(pairing)
    return TensorProductSubsetRules(
        [
            _gauss_rule_1d(marginal, npoints, bkd, checked)
            for marginal, npoints in zip(marginals, npoints_1d)
        ],
        bkd,
    )
