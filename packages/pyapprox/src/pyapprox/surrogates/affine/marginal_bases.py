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
polynomial_for_marginal(marginal, bkd)
    The exact family, or a numeric polynomial for any other continuous
    marginal.
transform_for_marginal(marginal, bkd)
    The map between the marginal's domain and the polynomial's.
create_basis_1d(marginal, bkd)
    A physical-domain basis for a marginal.
create_bases_1d(marginals, bkd)
    Physical-domain bases for several marginals.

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
from typing import Generic, List, Optional, Sequence, Union

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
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
        domain (discrete marginals, unbounded numeric ones).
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
    Discrete marginals get a family on their own support. Unshifted SciPy
    marginals: Poisson -> Charlier, binomial -> Krawtchouk,
    beta-binomial -> Hahn, and hypergeometric -> Hahn when its support
    is all of {0, ..., draws}. ``DiscreteChebyshevMarginal`` (discrete
    uniform) -> discrete Chebyshev. Any other SciPy or custom discrete
    marginal -> Lanczos on its probability masses.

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
        CharlierPolynomial1D,
        DiscreteChebyshevPolynomial1D,
        DiscreteNumericOrthonormalPolynomial1D,
        HahnPolynomial1D,
        HermitePolynomial1D,
        JacobiPolynomial1D,
        KrawtchoukPolynomial1D,
        LaguerrePolynomial1D,
        LegendrePolynomial1D,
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
            JacobiPolynomial1D(marginal.beta() - 1, marginal.alpha() - 1, bkd),
            BoundedAffineTransform1D(bkd, *marginal.bounds()),
        )
    if isinstance(marginal, GammaMarginal):
        return MarginalPolynomial(
            LaguerrePolynomial1D(bkd, rho=marginal.shape() - 1),
            UnboundedAffineTransform1D(bkd, loc=0.0, scale=marginal.scale()),
        )
    # The closed-form discrete families live on the unshifted support, so
    # a SciPy marginal with a nonzero loc takes the Lanczos route below.
    if isinstance(marginal, ScipyDiscreteMarginal) and (
        bkd.to_float(marginal.scales["loc"][0]) == 0.0
    ):
        shapes = marginal.shapes
        if marginal.name == "poisson":
            return MarginalPolynomial(
                CharlierPolynomial1D(bkd, mu=float(shapes["mu"])), None
            )
        if marginal.name == "binom":
            return MarginalPolynomial(
                KrawtchoukPolynomial1D(bkd, int(shapes["n"]), float(shapes["p"])),
                None,
            )
        if marginal.name == "betabinom":
            return MarginalPolynomial(
                HahnPolynomial1D(
                    bkd,
                    int(shapes["n"]),
                    float(shapes["a"]) - 1.0,
                    float(shapes["b"]) - 1.0,
                ),
                None,
            )
        if marginal.name == "hypergeom":
            # SciPy's hypergeom(M, n, N): N draws from M items holding n
            # successes. Hahn covers it when the support is all of
            # {0, ..., N}, i.e. n >= N and M - n >= N.
            total, successes, draws = (
                int(shapes["M"]),
                int(shapes["n"]),
                int(shapes["N"]),
            )
            if successes >= draws and total - successes >= draws:
                return MarginalPolynomial(
                    HahnPolynomial1D(
                        bkd,
                        draws,
                        -successes - 1.0,
                        -(total - successes) - 1.0,
                    ),
                    None,
                )
    if isinstance(marginal, DiscreteChebyshevMarginal):
        return MarginalPolynomial(
            DiscreteChebyshevPolynomial1D(bkd, marginal.nmasses()), None
        )
    if isinstance(marginal, (ScipyDiscreteMarginal, CustomDiscreteMarginal)):
        xk, pk = marginal.probability_masses()
        return MarginalPolynomial(
            DiscreteNumericOrthonormalPolynomial1D(bkd, xk, pk), None
        )
    return None


def polynomial_for_marginal(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> MarginalPolynomial[Array]:
    """Return the orthonormal polynomial for a marginal and its map.

    The exact family when :func:`exact_polynomial_for_marginal` has one;
    otherwise a numeric polynomial built from the marginal's density, on
    [-1, 1] with an affine map for a bounded marginal and on the
    marginal's own domain for an unbounded one.

    Raises
    ------
    ValueError
        If the marginal has no exact family and does not satisfy
        ``ContinuousMeasureProtocol`` (pdf, is_bounded, interval).
    """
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
    polynomial = ContinuousNumericOrthonormalPolynomial1D(marginal, bkd)
    if not marginal.is_bounded():
        return MarginalPolynomial(polynomial, None)
    return MarginalPolynomial(polynomial, _bounded_transform(marginal, bkd))


def _bounded_transform(
    marginal: ContinuousMeasureProtocol[Array], bkd: Backend[Array]
) -> BoundedAffineTransform1D[Array]:
    """The affine map from a bounded marginal's support onto [-1, 1]."""
    support = marginal.interval(1.0)
    return BoundedAffineTransform1D(
        bkd, bkd.to_float(support[0, 0]), bkd.to_float(support[0, 1])
    )


def transform_for_marginal(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> Univariate1DTransformProtocol[Array]:
    """Return the map from a marginal's domain onto its polynomial's.

    The affine map of the exact family; the identity for a discrete
    marginal, whose polynomial lives on its own support; the map onto
    [-1, 1] for any other bounded marginal.

    Raises
    ------
    ValueError
        For an unbounded marginal without an exact family: its numeric
        polynomial lives on the marginal's own domain, but no canonical
        domain exists to map a quadrature rule from.
    """
    exact = exact_polynomial_for_marginal(marginal, bkd)
    if exact is not None:
        if exact.transform is None:
            return IdentityTransform1D(bkd)
        return exact.transform
    if isinstance(marginal, ContinuousMeasureProtocol) and marginal.is_bounded():
        return _bounded_transform(marginal, bkd)
    raise ValueError(
        f"Cannot determine transform for marginal type {type(marginal).__name__}: "
        "it has no exact polynomial family and is not a bounded "
        "ContinuousMeasureProtocol."
    )


def create_basis_1d(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> Union[TransformedBasis1D[Array], NativeBasis1D[Array]]:
    """Create a physical-domain basis for a marginal distribution.

    Wraps the polynomial of :func:`polynomial_for_marginal`: in
    ``TransformedBasis1D`` with its affine map when it lives on a
    canonical domain, in ``NativeBasis1D`` when it lives on the
    marginal's own domain.

    Parameters
    ----------
    marginal : MarginalProtocol[Array]
        Marginal distribution instance (e.g., UniformMarginal, BetaMarginal).
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    TransformedBasis1D or NativeBasis1D
        Physical-domain basis wrapper.

    Raises
    ------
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
    pairing = polynomial_for_marginal(marginal, bkd)
    if pairing.transform is None:
        return NativeBasis1D(pairing.polynomial)
    return TransformedBasis1D(pairing.polynomial, pairing.transform)


def create_bases_1d(
    marginals: Sequence[MarginalProtocol[Array]], bkd: Backend[Array]
) -> List[Union[TransformedBasis1D[Array], NativeBasis1D[Array]]]:
    """Create physical-domain bases for multiple marginals.

    Parameters
    ----------
    marginals : Sequence[MarginalProtocol[Array]]
        List of marginal distribution instances.
    bkd : Backend[Array]
        Computational backend.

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
    return [create_basis_1d(m, bkd) for m in marginals]


__all__ = [
    "MarginalPolynomial",
    "exact_polynomial_for_marginal",
    "polynomial_for_marginal",
    "transform_for_marginal",
    "create_basis_1d",
    "create_bases_1d",
]
