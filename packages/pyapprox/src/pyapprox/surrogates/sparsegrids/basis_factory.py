"""Basis factory system for sparse grids.

This module provides factories that create univariate bases from marginal
distributions. Factories handle domain transforms internally, returning
bases that operate in user domain (not canonical domain).

Key classes:
- BasisFactoryProtocol: Protocol for basis factories
- GaussLagrangeFactory: Creates Lagrange basis with Gauss quadrature
- LejaLagrangeFactory: Creates Lagrange basis with Leja quadrature
- canonical_leja_sequence: A canonical Leja sequence to share between
  Leja factories explicitly
- ClenshawCurtisLagrangeFactory: Creates Lagrange basis with CC quadrature (nested)
- PiecewiseFactory: Creates piecewise polynomial basis of an injected class,
  with probability weights under the marginal
- PrebuiltBasisFactory: Wraps existing basis for migration

Key functions:
- get_bounds_from_marginal: Get integration bounds from marginal

Callers choose a basis by constructing its factory, one per dimension,
e.g. ``[GaussLagrangeFactory(m, bkd) for m in marginals]``.

Design notes:
- Lagrange interpolation is numerically stable in user domain for affine
  transforms because ratios cancel in the Lagrange formula
- Quadrature weights are NOT adjusted when transforming domains -
  orthonormal polynomials are constructed for the probability measure,
  so weights integrate correctly as-is
"""

from typing import (
    Callable,
    Generic,
    Optional,
    Protocol,
    Tuple,
    Type,
    runtime_checkable,
)

from pyapprox.polynomials.leja.protocols import (
    LejaOptimizerProtocol,
    LejaSequence1DProtocol,
    LejaWeightingProtocol,
)
from pyapprox.polynomials.leja.univariate import (
    LejaObjective,
    LejaSequence1D,
)
from pyapprox.polynomials.leja.weighting import ChristoffelWeighting
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    ClenshawCurtisQuadratureRule,
)
from pyapprox.polynomials.univariate.lagrange import LagrangeBasis1D
from pyapprox.polynomials.univariate.piecewisepoly import (
    DynamicPiecewiseBasis,
    EquidistantNodeGenerator,
    PiecewiseMeasureQuadratureRule,
    PiecewisePolynomialProtocol,
    PiecewiseQuadratic,
)
from pyapprox.polynomials.univariate.transforms import (
    IdentityTransform1D,
    Univariate1DTransformProtocol,
)
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.surrogates.affine.marginal_bases import (
    DefaultPairing,
    MarginalPolynomial,
    transform_for_marginal,
)
from pyapprox.surrogates.affine.marginal_quadrature import gauss_rule_for_marginal
from pyapprox.surrogates.affine.protocols import (
    Basis1DProtocol,
    InterpolationBasis1DProtocol,
)
from pyapprox.surrogates.sparsegrids.basis_setup import get_quadrature_rule
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class BasisFactoryProtocol(Protocol, Generic[Array]):
    """Protocol for factories that create univariate interpolation bases.

    Factories are used by sparse grids to create fresh basis instances
    for each subspace. This allows different subspaces to have different
    numbers of terms without sharing state.

    The factory handles domain transforms internally, so the basis
    operates in the user's domain (e.g., Uniform[0,1] returns samples
    in [0,1], not the canonical [-1,1]).

    The returned basis must satisfy InterpolationBasis1DProtocol, which
    requires: bkd(), set_nterms(), nterms(), __call__(), get_samples().
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def create_basis(self) -> InterpolationBasis1DProtocol[Array]:
        """Create a new interpolation basis instance.

        Returns a fresh basis that satisfies InterpolationBasis1DProtocol.
        For sparse grids, this is called once per dimension per subspace.
        """
        ...

    def is_nested(self) -> bool:
        """Return True if quadrature nodes are nested across levels.

        Nested quadrature rules (e.g., Clenshaw-Curtis, Leja) have the property
        that points at level l are a subset of points at level l+1. This allows
        for more efficient sample deduplication using basis indices rather than
        floating-point coordinate hashing.

        Returns
        -------
        bool
            True if the quadrature rule is nested, False otherwise.
        """
        ...


@runtime_checkable
class MarginalPairingProtocol(Protocol, Generic[Array]):
    """Pairs a marginal with its orthonormal polynomial and map.

    The factories here take one to choose the polynomial (Gauss, Leja)
    or the map (Clenshaw-Curtis) for their marginal; the default is
    :class:`~pyapprox.surrogates.affine.marginal_bases.DefaultPairing`.
    """

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        """Return a new polynomial for ``marginal`` and its map."""
        ...


def _checked_pairing(
    pairing: Optional[MarginalPairingProtocol[Array]],
) -> MarginalPairingProtocol[Array]:
    """Return ``pairing``, or ``DefaultPairing()`` when it is None.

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


class GaussLagrangeFactory(Generic[Array]):
    """Factory that creates Lagrange basis with Gauss quadrature from marginal.

    Uses :func:`~pyapprox.surrogates.affine.marginal_quadrature.gauss_rule_for_marginal`
    to compute distribution-specific Gauss quadrature points in the
    marginal's physical domain with probability-measure weights.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial whose Gauss rule is used, and its map.
        Default: ``DefaultPairing``.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate import UniformMarginal
    >>> bkd = NumpyBkd()
    >>> marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
    >>> factory = GaussLagrangeFactory(marginal, bkd)
    >>> basis = factory.create_basis()
    >>> basis.set_nterms(5)
    >>> samples, weights = basis.quadrature_rule()
    >>> # samples are in [0, 1], not [-1, 1]
    """

    def __init__(
        self,
        marginal: MarginalProtocol[Array],
        bkd: Backend[Array],
        pairing: Optional[MarginalPairingProtocol[Array]] = None,
    ) -> None:
        self._marginal = marginal
        self._bkd = bkd
        self._pairing = _checked_pairing(pairing)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _user_domain_quad_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Quadrature rule that returns user-domain points."""
        return gauss_rule_for_marginal(
            self._marginal, npoints, self._bkd, self._pairing
        )

    def create_basis(self) -> LagrangeBasis1D[Array]:
        """Create a Lagrange basis with user-domain Gauss quadrature.

        Returns
        -------
        LagrangeBasis1D[Array]
            Lagrange basis with quadrature points in user domain.
        """
        return LagrangeBasis1D(self._bkd, self._user_domain_quad_rule)

    def is_nested(self) -> bool:
        """Return False - Gauss quadrature points are not nested."""
        return False

    def __repr__(self) -> str:
        return f"GaussLagrangeFactory(marginal={self._marginal!r})"


def canonical_leja_sequence(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    weighting: Optional[LejaWeightingProtocol[Array]] = None,
    eps: float = 1e-6,
    objective_class: Optional[Type[LejaObjective[Array]]] = None,
    optimizer: Optional[LejaOptimizerProtocol[Array]] = None,
    pairing: Optional[MarginalPairingProtocol[Array]] = None,
) -> LejaSequence1D[Array]:
    """Return a Leja sequence on a marginal's canonical domain.

    The sequence uses the polynomial ``pairing`` (default
    ``DefaultPairing``) pairs with the marginal and searches the image,
    under the pair's transform,
    of the marginal's support (or of its central ``1 - eps`` interval
    when unbounded). It keeps the points it has computed and extends on
    request, so passing it to several ``LejaLagrangeFactory`` instances
    shares one computation: marginals with the same canonical measure,
    such as ``Uniform[0, 1]`` and ``Uniform[-5, 3]`` or any two
    Gaussians, have the same canonical sequence, and each factory maps
    its points through its own transform.

    Parameters
    ----------
    marginal : MarginalProtocol[Array]
        Defines the canonical measure, its polynomial and bounds.
    bkd : Backend[Array]
        Computational backend.
    weighting : LejaWeightingProtocol[Array], optional
        Default: ``ChristoffelWeighting(bkd)``.
    eps : float
        Probability mass outside the bounds of an unbounded marginal.
        Default: 1e-6.
    objective_class : Type[LejaObjective[Array]], optional
        Default: ``LejaObjective`` (one point at a time).
    optimizer : LejaOptimizerProtocol[Array], optional
        Default: SciPy's trust-constr
        (``ScipyTrustConstr(BackendCoordinates(bkd))``).
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial and map. Default: ``DefaultPairing``.

    Returns
    -------
    LejaSequence1D[Array]
        The canonical-domain sequence.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    """
    polynomial, transform = _paired_polynomial(marginal, bkd, _checked_pairing(pairing))
    return _canonical_sequence(
        polynomial, transform, marginal, bkd, weighting, eps, objective_class, optimizer
    )


def _paired_polynomial(
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    pairing: MarginalPairingProtocol[Array],
) -> Tuple[OrthonormalPolynomial1D[Array], Univariate1DTransformProtocol[Array]]:
    """The marginal's paired polynomial and the map onto its domain.

    One pairing gives both, so a sequence's bounds and the points mapped
    out of it use the transform the polynomial was paired with; a
    polynomial on the marginal's own support gets the identity.
    """
    pair = pairing.pair(marginal, bkd)
    if pair.transform is None:
        return pair.polynomial, IdentityTransform1D(bkd)
    return pair.polynomial, pair.transform


def _canonical_sequence(
    polynomial: OrthonormalPolynomial1D[Array],
    transform: Univariate1DTransformProtocol[Array],
    marginal: MarginalProtocol[Array],
    bkd: Backend[Array],
    weighting: Optional[LejaWeightingProtocol[Array]],
    eps: float,
    objective_class: Optional[Type[LejaObjective[Array]]],
    optimizer: Optional[LejaOptimizerProtocol[Array]],
) -> LejaSequence1D[Array]:
    """Build the Leja sequence of ``polynomial`` over the mapped bounds."""
    if weighting is None:
        weighting = ChristoffelWeighting(bkd)
    elif not isinstance(weighting, LejaWeightingProtocol):
        raise TypeError(
            "weighting must satisfy LejaWeightingProtocol, got "
            f"{type(weighting).__name__}"
        )
    if optimizer is None:
        from pyapprox.optimization.scipy.coordinates import BackendCoordinates
        from pyapprox.optimization.scipy.scipy_trust_constr import (
            ScipyTrustConstr,
        )

        optimizer = ScipyTrustConstr(BackendCoordinates(bkd))
    user_bounds = get_bounds_from_marginal(marginal, eps)
    # The orthonormal polynomial, and so the Christoffel weight built
    # from it, lives on the canonical domain, so the search runs over the
    # canonical bounds: searching user bounds and then mapping applies
    # the transform twice, which squeezes the points into part of the
    # domain (U[0,1] -> [0.5, 1]) or off it entirely (U[2,4] -> [5, 7]).
    canonical = transform.map_to_canonical(
        bkd.asarray([[user_bounds[0], user_bounds[1]]])
    )
    bounds = (bkd.to_float(canonical[0, 0]), bkd.to_float(canonical[0, 1]))
    return LejaSequence1D(
        bkd,
        polynomial,
        weighting,
        bounds,
        optimizer,
        objective_class=objective_class,
    )


class LejaLagrangeFactory(Generic[Array]):
    """Factory that creates Lagrange basis with Leja quadrature from marginal.

    The Leja sequence lives on the marginal's canonical domain and keeps
    the points it has computed, so every basis the factory creates, at
    every subspace level, reuses them (the points are nested). Each
    factory maps the canonical points through its marginal's transform.

    Without ``sequence`` the factory builds a private sequence on first
    use. Sharing is explicit: build one with
    :func:`canonical_leja_sequence` and pass it to every factory that
    should use it, e.g. one per dimension of identically distributed
    variables. Passing one sequence to several factories states that
    their marginals have the same canonical measure (same family and
    shape, any affine map); this is not checked.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    bkd : Backend[Array]
        Computational backend.
    weighting : LejaWeightingProtocol[Array], optional
        Weighting strategy for Leja optimization. Defaults to
        ``ChristoffelWeighting(bkd)``. Construct the one you want and
        pass it: ``PDFWeighting(bkd, marginal.pdf)`` and
        ``CompositeWeighting`` are in
        ``pyapprox.polynomials.leja``, and anything satisfying
        the protocol works without a library change.
    eps : float, optional
        Probability mass for bounds of unbounded distributions.
        Default: 1e-6 (captures 1-eps probability mass).
    objective_class : Type[LejaObjective[Array]], optional
        Objective the sequence optimizes to place each new point.
        Defaults to ``LejaObjective``, which adds one point at a time.
        ``TwoPointLejaObjective`` adds a pair, which avoids the
        zero-weight point a single addition can produce.
    optimizer : LejaOptimizerProtocol[Array], optional
        The run that places each Leja point. Defaults to SciPy's
        trust-constr with its default options
        (``ScipyTrustConstr(BackendCoordinates(bkd))``).
    sequence : LejaSequence1DProtocol[Array], optional
        A canonical-domain sequence to use, typically shared with other
        factories (see :func:`canonical_leja_sequence`). It already fixes
        the weighting, bounds, objective and optimizer, so none of
        ``weighting``, ``eps``, ``objective_class`` or ``optimizer`` may
        be passed with it.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the polynomial of a private sequence and the map of the
        canonical points onto the marginal's domain (also with
        ``sequence``). Default: ``DefaultPairing``.

    Raises
    ------
    TypeError
        If ``weighting``, ``sequence`` or ``pairing`` does not satisfy its
        protocol.
    ValueError
        If ``sequence`` is passed with a configuration of its own.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate import UniformMarginal
    >>> bkd = NumpyBkd()
    >>> marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
    >>> factory = LejaLagrangeFactory(marginal, bkd)
    >>> basis = factory.create_basis()
    >>> basis.set_nterms(5)
    >>> samples, weights = basis.quadrature_rule()

    Two identically distributed dimensions sharing one sequence:

    >>> other = UniformMarginal(lower=-5.0, upper=3.0, bkd=bkd)
    >>> sequence = canonical_leja_sequence(marginal, bkd)
    >>> factories = [
    ...     LejaLagrangeFactory(m, bkd, sequence=sequence)
    ...     for m in (marginal, other)
    ... ]
    """

    def __init__(
        self,
        marginal: MarginalProtocol[Array],
        bkd: Backend[Array],
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        eps: Optional[float] = None,
        objective_class: Optional[Type[LejaObjective[Array]]] = None,
        optimizer: Optional[LejaOptimizerProtocol[Array]] = None,
        sequence: Optional[LejaSequence1DProtocol[Array]] = None,
        pairing: Optional[MarginalPairingProtocol[Array]] = None,
    ) -> None:
        if weighting is not None and not isinstance(weighting, LejaWeightingProtocol):
            raise TypeError(
                "weighting must satisfy LejaWeightingProtocol, got "
                f"{type(weighting).__name__}"
            )
        if sequence is not None:
            if not isinstance(sequence, LejaSequence1DProtocol):
                raise TypeError(
                    "sequence must satisfy LejaSequence1DProtocol, got "
                    f"{type(sequence).__name__}"
                )
            given = [
                name
                for name, value in (
                    ("weighting", weighting),
                    ("eps", eps),
                    ("objective_class", objective_class),
                    ("optimizer", optimizer),
                )
                if value is not None
            ]
            if given:
                raise ValueError(
                    f"{', '.join(given)} cannot be passed with sequence, which "
                    "already fixes them; pass them to canonical_leja_sequence"
                )
        self._marginal = marginal
        self._bkd = bkd
        self._pairing = _checked_pairing(pairing)
        self._weighting = weighting
        self._objective_class = objective_class
        self._optimizer = optimizer
        self._eps = 1e-6 if eps is None else eps
        self._leja_seq: Optional[LejaSequence1DProtocol[Array]] = sequence
        self._transform: Optional[Univariate1DTransformProtocol[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _get_or_create_leja_sequence(self) -> LejaSequence1DProtocol[Array]:
        """Return the sequence, building a private one on first use.

        The transform that maps the canonical points out comes from the
        same pairing as a private sequence's polynomial and bounds.
        """
        if self._transform is None:
            polynomial, self._transform = _paired_polynomial(
                self._marginal, self._bkd, self._pairing
            )
            if self._leja_seq is None:
                self._leja_seq = _canonical_sequence(
                    polynomial,
                    self._transform,
                    self._marginal,
                    self._bkd,
                    self._weighting,
                    self._eps,
                    self._objective_class,
                    self._optimizer,
                )
        if self._leja_seq is None:
            raise RuntimeError("the Leja sequence was not built")
        return self._leja_seq

    def _user_domain_quad_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Quadrature rule that returns user-domain Leja points."""
        leja_seq = self._get_or_create_leja_sequence()
        if self._transform is None:
            raise RuntimeError(
                "_get_or_create_leja_sequence() failed to initialize transform"
            )
        canonical_pts, weights = leja_seq.quadrature_rule(npoints)
        user_pts = self._transform.map_from_canonical(canonical_pts)
        return user_pts, weights

    def create_basis(self) -> LagrangeBasis1D[Array]:
        """Create a Lagrange basis with user-domain Leja quadrature.

        The Leja sequence is cached, so subsequent calls reuse
        the same sequence (nested points).

        Returns
        -------
        LagrangeBasis1D[Array]
            Lagrange basis with Leja quadrature points in user domain.
        """
        self._get_or_create_leja_sequence()
        return LagrangeBasis1D(self._bkd, self._user_domain_quad_rule)

    def is_nested(self) -> bool:
        """Return True - Leja sequences are nested by construction."""
        return True

    def __repr__(self) -> str:
        return (
            f"LejaLagrangeFactory(marginal={self._marginal!r}, "
            f"sequence={self._leja_seq!r})"
        )


class ClenshawCurtisLagrangeFactory(Generic[Array]):
    """Factory that creates Lagrange basis with Clenshaw-Curtis quadrature.

    Clenshaw-Curtis points are nested: points at level l are a subset of
    points at level l+1. This makes them ideal for adaptive sparse grids
    where the hierarchical surplus should be stable.

    Important: Requires a compatible growth rule for proper nesting.
    Use ClenshawCurtisGrowthRule which gives n = 2^l + 1 points at level l
    (with level 0 giving 1 point).

    The weights are probability weights of the uniform measure on
    [-1, 1], and an affine map moves the points without changing them,
    so the rule integrates against a marginal only when that marginal is
    uniform. Any other marginal is refused: mapped points with uniform
    weights would integrate against the wrong density without an error.
    For a non-uniform marginal use Gauss or Leja points, which are
    weighted for it.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution; must be a ``UniformMarginal``.
    bkd : Backend[Array]
        Computational backend.
    pairing : MarginalPairingProtocol[Array], optional
        Chooses the map from [-1, 1] onto the marginal's domain (the
        pair's transform). Default: ``DefaultPairing``.

    Raises
    ------
    TypeError
        If ``pairing`` does not satisfy ``MarginalPairingProtocol``.
    ValueError
        If ``marginal`` is not a ``UniformMarginal``.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate import UniformMarginal
    >>> bkd = NumpyBkd()
    >>> marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
    >>> factory = ClenshawCurtisLagrangeFactory(marginal, bkd)
    >>> basis = factory.create_basis()
    >>> basis.set_nterms(5)  # Must be 1 or 2^l + 1
    >>> samples, weights = basis.quadrature_rule()
    >>> # samples are in [0, 1], not [-1, 1]
    """

    def __init__(
        self,
        marginal: MarginalProtocol[Array],
        bkd: Backend[Array],
        pairing: Optional[MarginalPairingProtocol[Array]] = None,
    ) -> None:
        # Imported here because the marginal modules load scipy.stats,
        # which importing this module should not.
        from pyapprox.probability.univariate.uniform import UniformMarginal

        if not isinstance(marginal, UniformMarginal):
            raise ValueError(
                "ClenshawCurtisLagrangeFactory needs a uniform marginal: its "
                "weights are uniform probability weights, so mapping the points "
                f"onto {type(marginal).__name__} would integrate against the "
                "wrong density. Use GaussLagrangeFactory or LejaLagrangeFactory "
                "for a non-uniform marginal."
            )
        self._marginal = marginal
        self._bkd = bkd
        self._pairing = _checked_pairing(pairing)
        self._cc_rule: Optional[ClenshawCurtisQuadratureRule[Array]] = None
        self._transform: Optional[Univariate1DTransformProtocol[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _setup(self) -> None:
        """Initialize Clenshaw-Curtis quadrature and transform (lazy)."""
        if self._cc_rule is None:
            self._cc_rule = ClenshawCurtisQuadratureRule(
                self._bkd, store=True, prob_measure=True
            )
            self._transform = transform_for_marginal(
                self._marginal, self._bkd, self._pairing
            )

    def _user_domain_quad_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Quadrature rule that returns user-domain CC points."""
        self._setup()
        if self._cc_rule is None:
            raise RuntimeError("_setup() failed to initialize CC rule")
        if self._transform is None:
            raise RuntimeError("_setup() failed to initialize transform")
        canonical_pts, weights = self._cc_rule(npoints)
        user_pts = self._transform.map_from_canonical(canonical_pts)
        return user_pts, weights

    def create_basis(self) -> LagrangeBasis1D[Array]:
        """Create a Lagrange basis with user-domain Clenshaw-Curtis quadrature.

        Returns
        -------
        LagrangeBasis1D[Array]
            Lagrange basis with CC quadrature points in user domain.
        """
        self._setup()
        return LagrangeBasis1D(self._bkd, self._user_domain_quad_rule)

    def is_nested(self) -> bool:
        """Return True - Clenshaw-Curtis points are nested."""
        return True

    def __repr__(self) -> str:
        return f"ClenshawCurtisLagrangeFactory(marginal={self._marginal!r})"


class PiecewiseFactory(Generic[Array]):
    """Factory that creates piecewise polynomial basis from marginal.

    The bases interpolate on equidistant nodes spanning the marginal's
    support, or all but ``eps`` of its mass when it is unbounded. Their
    quadrature weights are probability weights under the marginal, from
    one ``PiecewiseMeasureQuadratureRule`` shared by every basis the
    factory creates and cached by node count, so sparse-grid quadrature
    gives expectations under the input measure.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    bkd : Backend[Array]
        Computational backend.
    basis_class : Callable[[Array, Backend[Array]], PiecewisePolynomialProtocol[Array]]
        Builds the piecewise basis from nodes: ``PiecewiseLinear``,
        ``PiecewiseQuadratic``, ``PiecewiseCubic`` or any constructor of
        that form. Its node-count requirements (odd for quadratic,
        ``3k + 1`` for cubic) constrain the growth rule. Default
        ``PiecewiseQuadratic``.
    eps : float, optional
        Probability mass for bounds of unbounded distributions.
        Default: 1e-6.
    """

    def __init__(
        self,
        marginal: MarginalProtocol[Array],
        bkd: Backend[Array],
        basis_class: Callable[
            [Array, Backend[Array]], PiecewisePolynomialProtocol[Array]
        ] = PiecewiseQuadratic,
        eps: float = 1e-6,
    ) -> None:
        self._marginal = marginal
        self._bkd = bkd
        self._basis_class = basis_class
        self._eps = eps
        self._node_gen: Optional[EquidistantNodeGenerator[Array]] = None
        self._rule: Optional[PiecewiseMeasureQuadratureRule[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _setup(self) -> None:
        """Build the node generator and the shared weighted rule (lazy)."""
        if self._rule is None:
            bounds = get_bounds_from_marginal(self._marginal, self._eps)
            self._node_gen = EquidistantNodeGenerator(self._bkd, bounds)
            self._rule = PiecewiseMeasureQuadratureRule(
                self._marginal, self._basis_class, self._node_gen
            )

    def create_basis(self) -> InterpolationBasis1DProtocol[Array]:
        """Create a piecewise polynomial basis with probability weights.

        Returns
        -------
        InterpolationBasis1DProtocol[Array]
            Piecewise polynomial basis with dynamic node count support,
            whose quadrature weights come from the shared weighted rule.
            Satisfies InterpolationBasis1DProtocol.
        """
        self._setup()
        if self._node_gen is None or self._rule is None:
            raise RuntimeError("_setup() failed to build the weighted rule")
        return DynamicPiecewiseBasis(
            self._bkd, self._basis_class, self._node_gen, quadrature=self._rule
        )

    def is_nested(self) -> bool:
        """Return False - piecewise polynomial nodes are not necessarily nested."""
        return False

    def __repr__(self) -> str:
        return (
            f"PiecewiseFactory(marginal={self._marginal!r}, "
            f"basis_class={getattr(self._basis_class, '__name__', self._basis_class)})"
        )


class PrebuiltBasisFactory(Generic[Array]):
    """Factory that wraps an existing basis for migration.

    This factory allows existing code that uses pre-built bases to
    work with the new factory-based API. It extracts the quadrature rule
    from the prebuilt basis at construction time, then creates a fresh
    LagrangeBasis1D instance on each create_basis() call.

    This ensures independent state for each subspace in a sparse grid,
    matching the behavior of other factories (GaussLagrangeFactory, etc.).

    Parameters
    ----------
    basis : Basis1DProtocol[Array]
        Pre-built basis to wrap. Must have a quadrature rule method
        (gauss_rule_for_marginal or quadrature_rule).

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.polynomials.univariate import LagrangeBasis1D
    >>> from pyapprox.polynomials.univariate.globalpoly import (
    ...     ClenshawCurtisQuadratureRule,
    ... )
    >>> bkd = NumpyBkd()
    >>> cc_quad = ClenshawCurtisQuadratureRule(bkd, store=True)
    >>> basis = LagrangeBasis1D(bkd, cc_quad)
    >>> factory = PrebuiltBasisFactory(basis)
    >>> # Each create_basis() returns independent instance:
    >>> b1 = factory.create_basis()
    >>> b2 = factory.create_basis()
    >>> b1.set_nterms(3)
    >>> b2.set_nterms(5)
    >>> assert b1.nterms() == 3 and b2.nterms() == 5
    """

    def __init__(self, basis: Basis1DProtocol[Array]) -> None:
        self._bkd = basis.bkd()
        self._quad_rule = get_quadrature_rule(basis)  # Extract once at construction

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def create_basis(self) -> InterpolationBasis1DProtocol[Array]:
        """Create a fresh LagrangeBasis1D with the wrapped basis's quadrature rule.

        Returns a new LagrangeBasis1D instance each time, ensuring independent
        state for each subspace in a sparse grid.

        Returns
        -------
        InterpolationBasis1DProtocol[Array]
            Fresh Lagrange basis using the prebuilt basis's quadrature rule.
        """
        return LagrangeBasis1D(self._bkd, self._quad_rule)

    def is_nested(self) -> bool:
        """Return False - cannot determine nestedness for prebuilt basis.

        Conservative default: assume non-nested unless the wrapped basis
        explicitly indicates otherwise.
        """
        return False

    def __repr__(self) -> str:
        return f"PrebuiltBasisFactory(quad_rule={self._quad_rule!r})"


def get_bounds_from_marginal(
    marginal: MarginalProtocol[Array], eps: float = 1e-6
) -> Tuple[float, float]:
    """Get integration bounds from marginal.

    For bounded distributions, returns the full support.
    For unbounded distributions, returns the interval capturing
    (1-eps)*100% of the probability mass.

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    eps : float, optional
        For unbounded distributions, the probability mass outside
        the returned interval. Default: 1e-6.

    Returns
    -------
    Tuple[float, float]
        Lower and upper bounds.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate import UniformMarginal
    >>> bkd = NumpyBkd()
    >>> marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
    >>> get_bounds_from_marginal(marginal)
    (0.0, 1.0)
    """
    if marginal.is_bounded():
        bounds = marginal.interval(1.0)
    else:
        bounds = marginal.interval(1.0 - eps)

    return float(bounds[0, 0]), float(bounds[0, 1])


__all__ = [
    "BasisFactoryProtocol",
    "MarginalPairingProtocol",
    "GaussLagrangeFactory",
    "LejaLagrangeFactory",
    "canonical_leja_sequence",
    "ClenshawCurtisLagrangeFactory",
    "PiecewiseFactory",
    "PrebuiltBasisFactory",
    "get_bounds_from_marginal",
]
