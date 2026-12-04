"""Gauss quadrature for expectations under marginal distributions.

Pairs each marginal with its orthonormal polynomial
(:mod:`pyapprox.surrogates.affine.marginal_bases`) and maps that
polynomial's Gauss rule onto the marginal's domain. Weights sum to 1
(probability measure).

:mod:`pyapprox.quadrature` takes 1-D rules and never a marginal; these
helpers build those rules for the marginals the library provides, for
computing expectations E[f(X)] (:func:`cubature_for_marginals`) and for
integrating out input variables of a function
(:func:`marginal_subset_rules`, for ``FunctionMarginalizer``).
"""

from dataclasses import dataclass
from typing import Generic, Optional, Sequence, Tuple

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.quadrature.measures import ProductReference, ReferenceMeasure
from pyapprox.quadrature.pushforward import Cubature, PushforwardMeasure
from pyapprox.quadrature.subset_rules import TensorProductSubsetRules
from pyapprox.quadrature.tensor_reference import MixedMeasureTensorRule
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.surrogates.affine.marginal_bases import (
    MarginalPairingProtocol,
    MarginalPolynomial,
    _checked_pairing,
)
from pyapprox.util.backends.protocols import Array, Backend


def marginal_gauss_rule(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> AffineGaussRule[Array]:
    """Return the Gauss rule of a marginal's orthonormal polynomial.

    The polynomial and its map come from ``pairing`` (default
    :class:`~pyapprox.surrogates.affine.marginal_bases.DefaultPairing`);
    the rule's points lie in the marginal's domain and its weights sum
    to 1. The rule pickles, so factories may hold it.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    """
    pair = _checked_pairing(pairing).pair(marginal, bkd)
    return AffineGaussRule(pair.polynomial, pair.transform)


def gauss_rule_for_marginal(
    marginal: MarginalProtocol[Array],
    npoints: int,
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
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
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial and map. Default: ``DefaultPairing``.

    Returns
    -------
    points : Array
        Quadrature points in physical domain. Shape: (1, npoints)
    weights : Array
        Probability-measure weights summing to 1. Shape: (npoints, 1)
    """
    return marginal_gauss_rule(marginal, bkd, pairing)(npoints)


@dataclass(frozen=True)
class CanonicalMarginalReference(ReferenceMeasure, Generic[Array]):
    """One marginal on its polynomial's canonical domain.

    The image of the marginal under ``pairing.transform``: the measure
    ``pairing.polynomial`` is orthonormal under. Pushing it forward by
    the inverse map gives the marginal. The reference of
    :func:`cubature_for_marginals` is the
    :class:`~pyapprox.quadrature.measures.ProductReference` of one of
    these per variable.

    Raises
    ------
    ValueError
        If ``nvars`` is not 1.
    """

    pairing: MarginalPolynomial[Array]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.nvars != 1:
            raise ValueError(f"nvars must be 1, got {self.nvars}")


def marginal_canonical_rule(
    pairings: Sequence[MarginalPolynomial[Array]],
    npoints_1d: Sequence[int],
    bkd: Backend[Array],
) -> MixedMeasureTensorRule[Array]:
    """Return the tensor of the pairings' Gauss rules on their canonical domains.

    Factor i is the ``npoints_1d[i]``-point Gauss rule of
    ``pairings[i].polynomial``, declaring
    :class:`CanonicalMarginalReference` of that pairing; probability
    weights summing to 1.

    Parameters
    ----------
    pairings : Sequence[MarginalPolynomial[Array]]
        One per variable. Each Gauss rule raises its polynomial's number
        of terms as needed, so pass pairings no basis shares.
    npoints_1d : Sequence[int]
        Number of Gauss points per variable.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``pairings`` and ``npoints_1d`` differ in length.
    """
    if len(pairings) != len(npoints_1d):
        raise ValueError(
            f"pairings and npoints_1d must have the same length, "
            f"got {len(pairings)} and {len(npoints_1d)}"
        )
    return MixedMeasureTensorRule(
        [
            ReferenceRule1D(
                AffineGaussRule(pairing.polynomial),
                npoints,
                CanonicalMarginalReference(1, pairing),
                bkd,
            )
            for pairing, npoints in zip(pairings, npoints_1d)
        ]
    )


class MarginalCanonicalTransform(Generic[Array]):
    """Maps each variable from its polynomial's canonical domain to its marginal's.

    Accepts only a :class:`~pyapprox.quadrature.measures.ProductReference`
    whose factor i is the :class:`CanonicalMarginalReference` of this
    transform's pairing i, so the map and the measure cannot disagree.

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

    def check_reference(self, reference: ProductReference) -> None:
        """Raise unless ``reference`` was built from this transform's pairings.

        Raises
        ------
        TypeError
            If ``reference`` is not a ``ProductReference`` or a factor is
            not a :class:`CanonicalMarginalReference`.
        ValueError
            If it has another number of factors or pairs other
            polynomials or transforms.
        """
        if not isinstance(reference, ProductReference):
            raise TypeError(
                "MarginalCanonicalTransform maps a ProductReference, "
                f"got {type(reference).__name__}"
            )
        if len(reference.factors) != len(self._pairings):
            raise ValueError(
                f"reference has {len(reference.factors)} factors, "
                f"transform has {len(self._pairings)} pairings"
            )
        for ii, (ours, factor) in enumerate(zip(self._pairings, reference.factors)):
            if not isinstance(factor, CanonicalMarginalReference):
                raise TypeError(
                    f"factor {ii} must be a CanonicalMarginalReference, "
                    f"got {type(factor).__name__}"
                )
            if factor.pairing is not ours:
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
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> Cubature[Array, ProductReference]:
    """Return a tensor Gauss cubature for independent marginals.

    Each marginal is paired with its orthonormal polynomial by
    ``pairing`` (default
    :class:`~pyapprox.surrogates.affine.marginal_bases.DefaultPairing`).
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
    pairing : MarginalPairingProtocol[Array], optional
        Chooses each polynomial and map. Default: ``DefaultPairing``.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If ``marginals`` and ``npoints_1d`` differ in length, or a marginal
        has no polynomial (see ``polynomial_for_marginal``).
    """
    checked = _checked_pairing(pairing)
    pairings = tuple(checked.pair(marginal, bkd) for marginal in marginals)
    return Cubature(
        marginal_canonical_rule(pairings, npoints_1d, bkd),
        MarginalCanonicalTransform(pairings, bkd),
    )


def marginal_subset_rules(
    marginals: Sequence[MarginalProtocol[Array]],
    npoints_1d: Sequence[int],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> TensorProductSubsetRules[Array, PushforwardMeasure[Array, ProductReference]]:
    """Return subset rules for the product of independent marginals.

    Factor i is the 1-D :func:`cubature_for_marginals` of ``marginals[i]``
    with ``npoints_1d[i]`` Gauss points and the same ``pairing``, so the
    rule for any subset integrates against the product of those
    marginals (weights sum to 1) and reports it through ``measure()``.
    Use it to integrate out input variables of a function, e.g. for main
    effects in sensitivity analysis.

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
            cubature_for_marginals([marginal], [npoints], bkd, checked)
            for marginal, npoints in zip(marginals, npoints_1d)
        ]
    )
