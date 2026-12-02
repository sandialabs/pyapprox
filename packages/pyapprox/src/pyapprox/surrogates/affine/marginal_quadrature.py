"""Gauss quadrature for expectations under marginal distributions.

Pairs each marginal with its orthonormal polynomial
(:mod:`pyapprox.surrogates.affine.marginal_bases`) and maps that
polynomial's Gauss rule onto the marginal's domain. Weights sum to 1
(probability measure).

:mod:`pyapprox.quadrature` takes 1-D rules and never a marginal; these
helpers build those rules for the marginals the library provides, for
computing expectations E[f(X)], e.g. for marginalizing functions over
input distributions in sensitivity analysis.
"""

from typing import Generic, List, Sequence, Tuple

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.quadrature.tensor_product import (
    TensorProductQuadratureRule,
)
from pyapprox.surrogates.affine.marginal_bases import polynomial_for_marginal
from pyapprox.util.backends.protocols import Array, Backend


def marginal_gauss_rule(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> AffineGaussRule[Array]:
    """Return the Gauss rule of a marginal's orthonormal polynomial.

    The polynomial and its map come from
    :func:`~pyapprox.surrogates.affine.marginal_bases.polynomial_for_marginal`;
    the rule's points lie in the marginal's domain and its weights sum
    to 1. The rule pickles, so factories may hold it.
    """
    pairing = polynomial_for_marginal(marginal, bkd)
    return AffineGaussRule(pairing.polynomial, pairing.transform)


def gauss_rule_for_marginal(
    marginal: MarginalProtocol[Array],
    npoints: int,
    bkd: Backend[Array],
) -> Tuple[Array, Array]:
    """Create a Gauss quadrature rule for a marginal distribution.

    Returns quadrature points in the marginal's physical domain and
    probability-measure weights (summing to 1), for computing
    expectations E[f(X)].

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    npoints : int
        Number of quadrature points.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    points : Array
        Quadrature points in physical domain. Shape: (1, npoints)
    weights : Array
        Probability-measure weights summing to 1. Shape: (npoints, 1)
    """
    return marginal_gauss_rule(marginal, bkd)(npoints)


class ProbabilityMeasureQuadratureFactory(Generic[Array]):
    """Factory building probability-measure quadrature rules for variable subsets.

    Given ``integrate_indices``, builds a
    :class:`TensorProductQuadratureRule` using
    :func:`gauss_rule_for_marginal` with the actual marginal distributions.
    Weights sum to 1 (probability measure).

    This factory is intended for **probability-measure integration**,
    where one integrates out a subset of variables with respect to
    the probability distribution defined by the marginals. For
    Lebesgue-measure integration, use
    :class:`TensorProductQuadratureFactory` instead.

    Parameters
    ----------
    marginals : Sequence[MarginalProtocol[Array]]
        Marginal distributions for ALL variables.
    npoints_1d : List[int]
        Number of quadrature points per variable (for ALL variables).
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        marginals: Sequence[MarginalProtocol[Array]],
        npoints_1d: List[int],
        bkd: Backend[Array],
    ):
        if len(marginals) != len(npoints_1d):
            raise ValueError(
                f"marginals and npoints_1d must have the same length, "
                f"got {len(marginals)} and {len(npoints_1d)}"
            )
        self._marginals = marginals
        self._npoints_1d = npoints_1d
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def __call__(
        self, integrate_indices: List[int]
    ) -> TensorProductQuadratureRule[Array]:
        """Build a quadrature rule for the specified variable indices.

        Parameters
        ----------
        integrate_indices : List[int]
            Indices of variables to integrate out.

        Returns
        -------
        TensorProductQuadratureRule[Array]
            Quadrature rule with probability-measure weights (summing to 1)
            on the domain of the specified variables.
        """
        npts = [self._npoints_1d[i] for i in integrate_indices]
        rules = [
            marginal_gauss_rule(self._marginals[i], self._bkd)
            for i in integrate_indices
        ]
        return TensorProductQuadratureRule(self._bkd, rules, npts)
