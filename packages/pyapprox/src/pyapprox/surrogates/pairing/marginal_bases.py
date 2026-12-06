"""Pair probability marginals with their orthonormal polynomial bases.

Choosing the polynomial family orthonormal under a distribution is a UQ
convenience, so it lives here and not in :mod:`pyapprox.polynomials`,
which depends only on recurrence coefficients. A caller who knows the
family injects it directly, for example
``TransformedBasis1D(LegendrePolynomial1D(bkd),
BoundedAffineTransform1D(bkd, lb, ub))``; the functions here do that
choice for the marginals the library provides.

Functions
---------
exact_polynomial_for_marginal(marginal, bkd)
    The exact family for a built-in marginal, or None.
polynomial_for_marginal(marginal, bkd, transform=None)
    The exact family, or a numeric polynomial of the marginal's
    canonical image for any other continuous marginal.
canonical_transform(measure, bkd)
    The default affine map of a continuous measure onto its canonical
    domain.
transform_for_marginal(marginal, bkd, pairing=None)
    The map between the marginal's domain and the polynomial's.
create_basis_1d(marginal, bkd, pairing=None)
    A physical-domain basis for a marginal.
create_bases_1d(marginals, bkd, pairing=None)
    Physical-domain bases for several marginals.

The last three take a pairing object (``MarginalPairingProtocol``,
default ``DefaultPairing``, which is ``polynomial_for_marginal``), so a
caller can replace the library's choice of polynomial and map.

A numeric polynomial and the samples it is evaluated at are mapped by the
same transform object: the pairing builds the canonical measure,
``AffineImageMeasure(marginal, transform)``, and returns that transform
in the pair, so the density and the samples cannot use different maps.

Limits
------
A pair snapshots the marginal's parameters when it is built: changing
the marginal afterwards (for example its hyperparameters during a fit)
does not change a polynomial, map or rule already built from it; pair it
again. Some maps are built from floats, so no gradient reaches the
marginal through them: the Gamma scale, the location of a shifted
discrete family, and the interval end points ``canonical_transform``
reads, all pass through ``bkd.to_float``. Shape parameters (Beta,
Gamma) stay arrays and do carry gradients through the recurrence.

Example
-------
>>> from pyapprox.util.backends.numpy import NumpyBkd
>>> from pyapprox.probability import UniformMarginal, BetaMarginal
>>> bkd = NumpyBkd()
>>> # Uniform marginal on [0, 2]
>>> marginal = UniformMarginal(0.0, 2.0, bkd)
>>> basis = create_basis_1d(marginal, bkd)
>>> basis.set_nterms(5)
>>> samples = bkd.asarray([[0.0, 1.0, 2.0]])  # Physical domain
>>> values = basis(samples)  # Shape: (3, 5)
"""

from dataclasses import dataclass
from typing import (
    Generic,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Union,
    runtime_checkable,
)

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    ContinuousMeasureProtocol,
    ContinuousNumericOrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.transformed import (
    NativeBasis1D,
    TransformedBasis1D,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    IdentityTransform1D,
    UnboundedAffineTransform1D,
    Univariate1DTransformProtocol,
)
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.util.backends.protocols import Array, Backend


@dataclass(frozen=True)
class MarginalPolynomial(Generic[Array]):
    """An orthonormal polynomial paired with the map onto its domain.

    Attributes
    ----------
    polynomial : OrthonormalPolynomial1D[Array]
        Orthonormal under the marginal, pushed to the polynomial's domain.
    transform : Univariate1DTransformProtocol[Array] or None
        Maps the marginal's domain onto the polynomial's canonical one;
        ``None`` when the polynomial is defined on the marginal's own
        domain (an unshifted or numeric discrete family).
    """

    polynomial: OrthonormalPolynomial1D[Array]
    transform: Optional[Univariate1DTransformProtocol[Array]]


def exact_polynomial_for_marginal(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> Optional[MarginalPolynomial[Array]]:
    """Return the exact orthonormal family for a built-in marginal.

    Continuous marginals of the Askey scheme get their classical family
    on a canonical domain with an affine map: uniform -> Legendre,
    Gaussian -> probabilists' Hermite, beta -> Jacobi, gamma -> Laguerre.
    Discrete families live on the support {0, 1, ...}. SciPy marginals:
    Poisson -> Charlier, binomial -> Krawtchouk, beta-binomial -> Hahn,
    and hypergeometric -> Hahn when its support is all of {0, ..., draws},
    each with the shift ``x = loc + t`` when SciPy's ``loc`` is nonzero
    and no map otherwise. ``DiscreteChebyshevMarginal`` (discrete
    uniform) -> discrete Chebyshev. Any other discrete marginal -> the
    Stieltjes procedure on the marginal's own support: on its masses
    when the support is finite, and for a SciPy marginal with infinite
    support on a truncation grown until the rows requested settle
    (``LatticeStieltjesRecurrence``).

    Parameters
    ----------
    marginal : MarginalProtocol[Array]
        The marginal distribution.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    MarginalPolynomial[Array] or None
        ``None`` when the marginal is not one of those classes; a numeric
        polynomial is then the alternative (:func:`polynomial_for_marginal`).
    """
    # The marginal classes are imported here because their modules load
    # scipy.stats, which importing this module should not.
    from pyapprox.polynomials.univariate.globalpoly import (
        DiscreteChebyshevPolynomial1D,
        DiscreteNumericOrthonormalPolynomial1D,
        HermitePolynomial1D,
        JacobiPolynomial1D,
        LaguerrePolynomial1D,
        LegendrePolynomial1D,
    )
    from pyapprox.polynomials.univariate.globalpoly.numeric import (
        LatticeStieltjesRecurrence,
    )
    from pyapprox.polynomials.univariate.transforms import (
        UnboundedAffineTransform1D,
    )
    from pyapprox.probability.univariate.beta import BetaMarginal
    from pyapprox.probability.univariate.discrete import (
        CustomDiscreteMarginal,
        DiscreteChebyshevMarginal,
    )
    from pyapprox.probability.univariate.gamma import GammaMarginal
    from pyapprox.probability.univariate.gaussian import GaussianMarginal
    from pyapprox.probability.univariate.scipy_discrete import (
        ScipyDiscreteMarginal,
    )
    from pyapprox.probability.univariate.uniform import UniformMarginal

    if isinstance(marginal, UniformMarginal):
        return MarginalPolynomial(
            LegendrePolynomial1D(bkd),
            BoundedAffineTransform1D(bkd, marginal.lower(), marginal.upper()),
        )
    if isinstance(marginal, GaussianMarginal):
        return MarginalPolynomial(
            HermitePolynomial1D(bkd, rho=0.0, prob_meas=True),
            UnboundedAffineTransform1D(
                bkd, loc=marginal.mean_value(), scale=marginal.std()
            ),
        )
    if isinstance(marginal, BetaMarginal):
        return MarginalPolynomial(
            # The shape parameters stay arrays, so gradients reach them
            # through the recurrence.
            JacobiPolynomial1D(marginal.beta()[0] - 1, marginal.alpha()[0] - 1, bkd),
            BoundedAffineTransform1D(bkd, *marginal.bounds()),
        )
    if isinstance(marginal, GammaMarginal):
        return MarginalPolynomial(
            LaguerrePolynomial1D(bkd, rho=marginal.shape()[0] - 1),
            # The scale is a float because UnboundedAffineTransform1D takes
            # floats; it is not differentiable here.
            UnboundedAffineTransform1D(
                bkd, loc=0.0, scale=bkd.to_float(marginal.scale())
            ),
        )
    if isinstance(marginal, ScipyDiscreteMarginal):
        family = _closed_form_discrete_family(marginal.name, marginal.shapes, bkd)
        if family is not None:
            # The family lives on the unshifted support {0, 1, ...}; a
            # nonzero loc shifts it, x = loc + t
            loc = bkd.to_float(marginal.scales["loc"][0])
            shift = None if loc == 0.0 else UnboundedAffineTransform1D(bkd, loc, 1.0)
            return MarginalPolynomial(family, shift)
    if isinstance(marginal, DiscreteChebyshevMarginal):
        return MarginalPolynomial(
            DiscreteChebyshevPolynomial1D(bkd, marginal.nmasses()), None
        )
    if isinstance(marginal, ScipyDiscreteMarginal) and not marginal.is_bounded():
        return MarginalPolynomial(
            OrthonormalPolynomial1D(LatticeStieltjesRecurrence(marginal, bkd)), None
        )
    if isinstance(marginal, (ScipyDiscreteMarginal, CustomDiscreteMarginal)):
        xk, pk = marginal.probability_masses()
        return MarginalPolynomial(
            DiscreteNumericOrthonormalPolynomial1D(bkd, xk, pk), None
        )
    return None


def _closed_form_discrete_family(
    name: str, shapes: Mapping[str, float], bkd: Backend[Array]
) -> Optional[OrthonormalPolynomial1D[Array]]:
    """The closed-form family of a SciPy discrete distribution on {0, 1, ...}.

    Poisson -> Charlier, binomial -> Krawtchouk, beta-binomial -> Hahn,
    and hypergeometric -> Hahn when its support is all of {0, ..., draws};
    None for any other. ``name`` and ``shapes`` are the SciPy
    distribution's name and shape parameters.
    """
    from pyapprox.polynomials.univariate.globalpoly import (
        CharlierPolynomial1D,
        HahnPolynomial1D,
        KrawtchoukPolynomial1D,
    )

    if name == "poisson":
        return CharlierPolynomial1D(bkd, mu=float(shapes["mu"]))
    if name == "binom":
        return KrawtchoukPolynomial1D(bkd, int(shapes["n"]), float(shapes["p"]))
    if name == "betabinom":
        return HahnPolynomial1D(
            bkd,
            int(shapes["n"]),
            float(shapes["a"]) - 1.0,
            float(shapes["b"]) - 1.0,
        )
    if name == "hypergeom":
        # SciPy's hypergeom(M, n, N): N draws from M items holding n
        # successes. Hahn covers it when the support is all of
        # {0, ..., N}, i.e. n >= N and M - n >= N.
        total, successes, draws = (
            int(shapes["M"]),
            int(shapes["n"]),
            int(shapes["N"]),
        )
        if successes >= draws and total - successes >= draws:
            return HahnPolynomial1D(
                bkd,
                draws,
                -successes - 1.0,
                -(total - successes) - 1.0,
            )
    return None


def polynomial_for_marginal(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    transform: Optional[Univariate1DTransformProtocol[Array]] = None,
) -> MarginalPolynomial[Array]:
    """Return the orthonormal polynomial for a marginal and its map.

    Without ``transform``: the exact family when
    :func:`exact_polynomial_for_marginal` has one; otherwise a numeric
    polynomial of the marginal's image under :func:`canonical_transform`.
    With ``transform``: the numeric polynomial of the marginal's image
    under it, whatever the marginal, so a caller chooses the map (for
    example from a distribution's own location and scale). Either way
    the transform in the pair is the one object the density was mapped
    with.

    Raises
    ------
    ValueError
        If a numeric polynomial is needed and the marginal does not
        satisfy ``ContinuousMeasureProtocol`` (pdf, is_bounded, interval).
    """
    if transform is None:
        exact = exact_polynomial_for_marginal(marginal, bkd)
        if exact is not None:
            return exact
    if not isinstance(marginal, ContinuousMeasureProtocol):
        raise ValueError(
            f"Cannot determine basis for marginal type {type(marginal).__name__}: "
            "it has no exact polynomial family and does not satisfy "
            "ContinuousMeasureProtocol (pdf, is_bounded, interval). Inject "
            "the polynomial instead, e.g. TransformedBasis1D(poly, transform)."
        )
    if transform is None:
        transform = canonical_transform(marginal, bkd)
    polynomial = ContinuousNumericOrthonormalPolynomial1D(
        AffineImageMeasure(marginal, transform), bkd
    )
    return MarginalPolynomial(polynomial, transform)


def canonical_transform(
    measure: ContinuousMeasureProtocol[Array], bkd: Backend[Array]
) -> Univariate1DTransformProtocol[Array]:
    """Return the default affine map of a measure onto its canonical domain.

    A bounded measure's support maps onto [-1, 1]. An unbounded measure
    is centered on the midpoint of its central 50% interval and scaled
    by the half-width of its central 68.27% interval (the standard
    deviation for a Gaussian), using only the measure's intervals.
    Working on the canonical domain keeps the recursion coefficients and
    their integrals well scaled whatever the measure's location and
    scale.
    """
    if measure.is_bounded():
        support = measure.interval(1.0)
        return BoundedAffineTransform1D(
            bkd, bkd.to_float(support[0, 0]), bkd.to_float(support[0, 1])
        )
    half = measure.interval(0.5)
    one_sigma = measure.interval(0.6827)
    loc = 0.5 * (bkd.to_float(half[0, 0]) + bkd.to_float(half[0, 1]))
    scale = 0.5 * (bkd.to_float(one_sigma[0, 1]) - bkd.to_float(one_sigma[0, 0]))
    return UnboundedAffineTransform1D(bkd, loc, scale)


@runtime_checkable
class MarginalPairingProtocol(Protocol, Generic[Array]):
    """Pairs a marginal with its orthonormal polynomial and map.

    The functions of this module take one, so a caller can replace the
    library's choice (for example a map built from a SciPy
    distribution's own ``loc`` and ``scale``) without a library change.
    """

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        """Return a new polynomial for ``marginal`` and its map."""
        ...


class DefaultPairing(Generic[Array]):
    """The library's pairing: :func:`polynomial_for_marginal`.

    The exact family for a built-in marginal, otherwise a numeric
    polynomial of the marginal's image under :func:`canonical_transform`.
    Each call returns a new polynomial, so callers may raise its number
    of terms freely. Holds no state, so it pickles.
    """

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        """Return :func:`polynomial_for_marginal` of ``marginal``."""
        return polynomial_for_marginal(marginal, bkd)

    def __repr__(self) -> str:
        return "DefaultPairing()"


def _checked_pairing(
    pairing: Optional[MarginalPairingProtocol[Array]],
) -> MarginalPairingProtocol[Array]:
    """Return ``pairing``, or the default when it is None.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    """
    if pairing is None:
        return DefaultPairing()
    if not isinstance(pairing, MarginalPairingProtocol):
        raise TypeError(
            "pairing must satisfy MarginalPairingProtocol, "
            f"got {type(pairing).__name__}"
        )
    return pairing


def transform_for_marginal(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> Univariate1DTransformProtocol[Array]:
    """Return the map from a marginal's domain onto its polynomial's.

    The transform of the pairing's pair (default
    :class:`DefaultPairing`), or the identity when the polynomial lives
    on the marginal's own support.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If the default pairing finds no polynomial for the marginal.
    """
    transform = _checked_pairing(pairing).pair(marginal, bkd).transform
    if transform is None:
        return IdentityTransform1D(bkd)
    return transform


def create_basis_1d(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> Union[TransformedBasis1D[Array], NativeBasis1D[Array]]:
    """Create a physical-domain basis for a marginal distribution.

    Wraps the polynomial of the pairing's pair (default
    :class:`DefaultPairing`): in ``TransformedBasis1D`` with its affine
    map when it lives on a canonical domain, in ``NativeBasis1D`` when it
    lives on the marginal's own domain.

    Parameters
    ----------
    marginal : MarginalProtocol[Array]
        Marginal distribution instance (e.g., UniformMarginal, BetaMarginal).
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial and map. Default: :class:`DefaultPairing`.

    Returns
    -------
    TransformedBasis1D or NativeBasis1D
        Physical-domain basis wrapper.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If no polynomial/transform can be determined for the marginal.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability import UniformMarginal
    >>> bkd = NumpyBkd()
    >>> marginal = UniformMarginal(0.0, 1.0, bkd)
    >>> basis = create_basis_1d(marginal, bkd)
    >>> basis.set_nterms(5)
    >>> samples = bkd.asarray([[0.0, 0.5, 1.0]])  # Physical domain [0, 1]
    >>> values = basis(samples)
    """
    pair = _checked_pairing(pairing).pair(marginal, bkd)
    if pair.transform is None:
        return NativeBasis1D(pair.polynomial)
    return TransformedBasis1D(pair.polynomial, pair.transform)


def create_bases_1d(
    marginals: Sequence[MarginalProtocol[Array]],
    bkd: Backend[Array],
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> List[Union[TransformedBasis1D[Array], NativeBasis1D[Array]]]:
    """Create physical-domain bases for multiple marginals.

    Parameters
    ----------
    marginals : Sequence[MarginalProtocol[Array]]
        List of marginal distribution instances.
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses each polynomial and map. Default: :class:`DefaultPairing`.

    Returns
    -------
    List[TransformedBasis1D or NativeBasis1D]
        List of physical-domain basis wrappers, one per marginal.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability import UniformMarginal, GaussianMarginal
    >>> bkd = NumpyBkd()
    >>> marginals = [
    ...     UniformMarginal(0.0, 1.0, bkd),
    ...     GaussianMarginal(0.0, 1.0, bkd),
    ... ]
    >>> bases = create_bases_1d(marginals, bkd)
    >>> len(bases)
    2
    """
    checked = _checked_pairing(pairing)
    return [create_basis_1d(m, bkd, checked) for m in marginals]


__all__ = [
    "MarginalPolynomial",
    "MarginalPairingProtocol",
    "DefaultPairing",
    "exact_polynomial_for_marginal",
    "polynomial_for_marginal",
    "transform_for_marginal",
    "create_basis_1d",
    "create_bases_1d",
]
