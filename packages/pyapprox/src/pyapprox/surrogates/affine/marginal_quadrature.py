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

from dataclasses import dataclass
from typing import Generic, List, Sequence, Tuple

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.quadrature.measures import ReferenceMeasure
from pyapprox.quadrature.pushforward import Cubature
from pyapprox.quadrature.tensor_product import (
    TensorProductQuadratureRule,
)
from pyapprox.surrogates.affine.marginal_bases import (
    MarginalPolynomial,
    polynomial_for_marginal,
)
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


@dataclass(frozen=True)
class CanonicalMarginalsReference(ReferenceMeasure, Generic[Array]):
    """Independent marginals, each on its polynomial's canonical domain.

    Factor i is the image of marginal i under ``pairings[i].transform``:
    the measure ``pairings[i].polynomial`` is orthonormal under. Pushing
    it forward by the inverse maps (:class:`MarginalCanonicalTransform`)
    gives the product of the marginals.

    Raises
    ------
    ValueError
        If ``nvars`` differs from the number of pairings.
    """

    pairings: Tuple[MarginalPolynomial[Array], ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.nvars != len(self.pairings):
            raise ValueError(
                f"nvars is {self.nvars} but there are {len(self.pairings)} pairings"
            )


class MarginalCanonicalRule(Generic[Array]):
    """Tensor product of the pairings' Gauss rules on their canonical domains.

    A reference rule for :class:`CanonicalMarginalsReference`: points on
    each polynomial's canonical domain, probability weights summing to 1.

    Parameters
    ----------
    pairings : Sequence[MarginalPolynomial[Array]]
        One per variable. The rule raises each polynomial's number of
        terms as needed, so pass pairings no basis shares.
    npoints_1d : Sequence[int]
        Number of Gauss points per variable.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``pairings`` and ``npoints_1d`` differ in length.
    """

    def __init__(
        self,
        pairings: Sequence[MarginalPolynomial[Array]],
        npoints_1d: Sequence[int],
        bkd: Backend[Array],
    ) -> None:
        if len(pairings) != len(npoints_1d):
            raise ValueError(
                f"pairings and npoints_1d must have the same length, "
                f"got {len(pairings)} and {len(npoints_1d)}"
            )
        self._bkd = bkd
        self._reference = CanonicalMarginalsReference(len(pairings), tuple(pairings))
        rules = [AffineGaussRule(pairing.polynomial) for pairing in pairings]
        self._rule = TensorProductQuadratureRule(bkd, rules, list(npoints_1d))

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def reference_measure(self) -> CanonicalMarginalsReference[Array]:
        """Return the marginals on their canonical domains."""
        return self._reference

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._reference.nvars

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._rule.nsamples()

    def __call__(self) -> Tuple[Array, Array]:
        """Return canonical points (nvars, n) and weights (n,) summing to 1."""
        return self._rule()


class MarginalCanonicalTransform(Generic[Array]):
    """Maps each variable from its polynomial's canonical domain to its marginal's.

    Accepts only the :class:`CanonicalMarginalsReference` built from the
    same pairings, so the map and the measure cannot disagree.

    Parameters
    ----------
    pairings : Sequence[MarginalPolynomial[Array]]
        One per variable; a pairing without a transform leaves its
        variable unchanged.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self, pairings: Sequence[MarginalPolynomial[Array]], bkd: Backend[Array]
    ) -> None:
        self._pairings = tuple(pairings)
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return len(self._pairings)

    def check_reference(self, reference: CanonicalMarginalsReference[Array]) -> None:
        """Raise unless ``reference`` was built from this transform's pairings.

        Raises
        ------
        TypeError
            If ``reference`` is not a :class:`CanonicalMarginalsReference`.
        ValueError
            If it pairs other polynomials or transforms.
        """
        if not isinstance(reference, CanonicalMarginalsReference):
            raise TypeError(
                "MarginalCanonicalTransform maps a CanonicalMarginalsReference, "
                f"got {type(reference).__name__}"
            )
        if len(reference.pairings) != len(self._pairings) or any(
            ours is not theirs
            for ours, theirs in zip(self._pairings, reference.pairings)
        ):
            raise ValueError("reference was built from different pairings")

    def map_from_reference(self, samples: Array) -> Array:
        """Map canonical points (nvars, n) onto the marginals' domains.

        Raises
        ------
        ValueError
            If ``samples`` is not (nvars, n).
        """
        nvars = len(self._pairings)
        if samples.ndim != 2 or samples.shape[0] != nvars:
            raise ValueError(
                f"samples must have shape ({nvars}, n), got {tuple(samples.shape)}"
            )
        rows = []
        for ii, pairing in enumerate(self._pairings):
            row = samples[ii : ii + 1]
            if pairing.transform is not None:
                row = pairing.transform.map_from_canonical(row)
            rows.append(row)
        return self._bkd.concatenate(rows, axis=0)


def cubature_for_marginals(
    marginals: Sequence[MarginalProtocol[Array]],
    npoints_1d: Sequence[int],
    bkd: Backend[Array],
) -> Cubature[Array, CanonicalMarginalsReference[Array]]:
    """Return a tensor Gauss cubature for independent marginals.

    Each marginal is paired with its orthonormal polynomial by
    :func:`~pyapprox.surrogates.affine.marginal_bases.polynomial_for_marginal`.
    The reference rule is the tensor product of the polynomials' Gauss
    rules on their canonical domains; the transform maps each variable
    onto its marginal's domain. The cubature integrates against the
    product of the marginals: ``integrate(f)`` returns E[f(X)].

    Parameters
    ----------
    marginals : Sequence[MarginalProtocol[Array]]
        One marginal per variable.
    npoints_1d : Sequence[int]
        Number of Gauss points per variable.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``marginals`` and ``npoints_1d`` differ in length, or a marginal
        has no polynomial (see ``polynomial_for_marginal``).
    """
    pairings = tuple(polynomial_for_marginal(marginal, bkd) for marginal in marginals)
    return Cubature(
        MarginalCanonicalRule(pairings, npoints_1d, bkd),
        MarginalCanonicalTransform(pairings, bkd),
    )
