"""Basis factory system for sparse grids.

This module provides factories that create univariate bases from marginal
distributions. Factories handle domain transforms internally, returning
bases that operate in user domain (not canonical domain).

Key classes:
- BasisFactoryProtocol: Protocol for basis factories
- GaussLagrangeFactory: Creates Lagrange basis with Gauss quadrature
- LejaLagrangeFactory: Creates Lagrange basis with Leja quadrature (cached)
- LejaSequenceCache: Shares canonical Leja sequences between Leja factories
- ClenshawCurtisLagrangeFactory: Creates Lagrange basis with CC quadrature (nested)
- PiecewiseFactory: Creates piecewise polynomial basis of an injected class,
  with probability weights under the marginal
- PrebuiltBasisFactory: Wraps existing basis for migration

Key functions:
- get_transform_from_marginal: Get appropriate domain transform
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

from collections.abc import Hashable
from typing import (
    Any,
    Callable,
    Dict,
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
from pyapprox.polynomials.univariate.registry import (
    _lookup_analytical,
    get_transform_from_marginal,
)
from pyapprox.polynomials.univariate.transforms import (
    Univariate1DTransformProtocol,
)
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.surrogates.affine.marginal_bases import polynomial_for_marginal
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

    def __init__(self, marginal: MarginalProtocol[Array], bkd: Backend[Array]) -> None:
        self._marginal = marginal
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _user_domain_quad_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Quadrature rule that returns user-domain points."""
        return gauss_rule_for_marginal(self._marginal, npoints, self._bkd)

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


class LejaSequenceCache:
    """Memo of canonical-domain Leja sequences shared between factories.

    Computing a Leja sequence runs one optimization per point, so
    ``LejaLagrangeFactory`` builds it on the canonical domain of the
    marginal and looks it up here first. Marginals related by an affine
    map, such as ``Uniform[0, 1]`` and ``Uniform[-5, 3]`` or any two
    Gaussians, have the same canonical measure, orthonormal polynomials
    and Christoffel weighting, and so the same canonical sequence; each
    factory maps the shared points into its own domain. A stored
    sequence extends itself when a factory asks for more points.

    Keys are built by ``LejaLagrangeFactory`` from everything that
    changes the sequence, the backend included, so a key also fixes the
    array type of the sequence stored under it. Entries are never
    evicted; call ``clear`` to release them.
    """

    def __init__(self) -> None:
        # Values hold sequences of every backend; the backend is part of
        # each key, so a lookup returns the array type its caller uses.
        self._sequences: Dict[Hashable, LejaSequence1DProtocol[Any]] = {}

    def get_or_create(
        self,
        key: Hashable,
        create: Callable[[], LejaSequence1DProtocol[Array]],
    ) -> LejaSequence1DProtocol[Array]:
        """Return the sequence stored under ``key``, creating it if absent.

        Parameters
        ----------
        key : Hashable
            Identifies the canonical sequence.
        create : Callable[[], LejaSequence1DProtocol[Array]]
            Builds the sequence when no entry exists for ``key``.

        Returns
        -------
        LejaSequence1DProtocol[Array]
            The shared canonical-domain sequence.
        """
        sequence = self._sequences.get(key)
        if sequence is None:
            sequence = create()
            self._sequences[key] = sequence
        return sequence

    def nsequences(self) -> int:
        """Return the number of stored sequences."""
        return len(self._sequences)

    def clear(self) -> None:
        """Remove every stored sequence."""
        self._sequences.clear()

    def __repr__(self) -> str:
        return f"LejaSequenceCache(nsequences={self.nsequences()})"


# Shared by every LejaLagrangeFactory constructed without a cache, so
# affinely related marginals reuse one sequence by default.
_DEFAULT_LEJA_SEQUENCE_CACHE = LejaSequenceCache()

# Number of recursion-coefficient rows that identify a canonical
# polynomial family and its shape parameters in a cache key.
_NKEY_RECURSION_COEFFICIENTS = 16


class LejaLagrangeFactory(Generic[Array]):
    """Factory that creates Lagrange basis with Leja quadrature from marginal.

    Uses a cached Leja sequence so that points are nested and reused
    across different basis instances and subspace levels. The sequence
    is computed on the marginal's canonical domain and stored in a
    ``LejaSequenceCache``, so factories whose marginals differ only by an
    affine map share one sequence, each mapping its points through its
    own transform.

    A sequence is shared only when its key is exact: the marginal has an
    analytical canonical polynomial, the weighting is
    ``ChristoffelWeighting`` and the optimizer is the default one. A
    custom marginal (numeric polynomial), any other weighting or an
    injected optimizer gives the factory a private sequence, because the
    cache cannot tell whether two such configurations produce the same
    points.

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
    cache : LejaSequenceCache, optional
        Where shareable canonical sequences are stored. Defaults to one
        process-wide cache, so sharing happens without configuration;
        pass a new ``LejaSequenceCache()`` to isolate a group of
        factories.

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
    """

    def __init__(
        self,
        marginal: MarginalProtocol[Array],
        bkd: Backend[Array],
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        eps: float = 1e-6,
        objective_class: Optional[Type[LejaObjective[Array]]] = None,
        optimizer: Optional[LejaOptimizerProtocol[Array]] = None,
        cache: Optional[LejaSequenceCache] = None,
    ) -> None:
        if weighting is None:
            weighting = ChristoffelWeighting(bkd)
        elif not isinstance(weighting, LejaWeightingProtocol):
            raise TypeError(
                "weighting must satisfy LejaWeightingProtocol, got "
                f"{type(weighting).__name__}"
            )
        if cache is None:
            cache = _DEFAULT_LEJA_SEQUENCE_CACHE
        elif not isinstance(cache, LejaSequenceCache):
            raise TypeError(
                f"cache must be a LejaSequenceCache, got {type(cache).__name__}"
            )
        # Only the default optimizer has a known configuration, so only
        # its sequences can be keyed and shared.
        self._default_optimizer = optimizer is None
        if optimizer is None:
            from pyapprox.optimization.scipy.coordinates import (
                BackendCoordinates,
            )
            from pyapprox.optimization.scipy.scipy_trust_constr import (
                ScipyTrustConstr,
            )

            optimizer = ScipyTrustConstr(BackendCoordinates(bkd))
        self._marginal = marginal
        self._bkd = bkd
        self._weighting = weighting
        self._objective_class = objective_class
        self._optimizer = optimizer
        self._eps = eps
        self._cache = cache
        self._leja_seq: Optional[LejaSequence1DProtocol[Array]] = None
        self._transform: Optional[Univariate1DTransformProtocol[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def _sequence_key(
        self,
        poly: Optional[OrthonormalPolynomial1D[Array]],
        bounds: Tuple[float, float],
    ) -> Optional[Hashable]:
        """Return the cache key of the canonical sequence, or None.

        The key holds everything that changes the canonical sequence:
        the polynomial family and the leading recursion coefficients
        (which fix its shape parameters), the canonical bounds (which
        also fix the initial point), the weighting kind, the objective
        class, ``eps`` and the backend. None means the configuration
        cannot be keyed exactly and the sequence is not shared.
        """
        if not self._default_optimizer:
            return None
        # Exactly ChristoffelWeighting: a subclass may weight differently.
        weighting_class: type = type(self._weighting)
        if weighting_class is not ChristoffelWeighting:
            return None
        if poly is None or poly.operates_in_physical_domain():
            return None
        poly.set_nterms(_NKEY_RECURSION_COEFFICIENTS)
        rcoefs = tuple(
            self._bkd.to_float(coef)
            for coef in self._bkd.flatten(poly.recursion_coefficients())
        )
        # Rounding absorbs last-bit differences between canonical bounds
        # mapped from different user domains (for example two Gaussians).
        canonical_bounds = (round(bounds[0], 12), round(bounds[1], 12))
        objective_class = (
            LejaObjective if self._objective_class is None else self._objective_class
        )
        return (
            type(poly),
            rcoefs,
            canonical_bounds,
            ChristoffelWeighting,
            objective_class,
            self._eps,
            self._bkd,
        )

    def _get_or_create_leja_sequence(self) -> LejaSequence1DProtocol[Array]:
        """Get or create the cached Leja sequence."""
        if self._leja_seq is not None:
            return self._leja_seq

        # Get polynomial using registry
        entry = _lookup_analytical(self._marginal)
        key_poly: Optional[OrthonormalPolynomial1D[Array]] = None
        if entry is not None:
            poly = entry.polynomial_factory(self._marginal, self._bkd)
            # A separate instance, so computing the key leaves the
            # sequence's polynomial untouched.
            candidate = entry.polynomial_factory(self._marginal, self._bkd)
            if isinstance(candidate, OrthonormalPolynomial1D):
                key_poly = candidate
            self._transform = get_transform_from_marginal(self._marginal, self._bkd)
        else:
            # Fallback for custom marginals: the numeric polynomial of the
            # marginal's canonical image, with the transform that image
            # was built with (one object for density and samples); its
            # sequence is not shared.
            pair = polynomial_for_marginal(self._marginal, self._bkd)
            poly = pair.polynomial
            if pair.transform is None:
                raise ValueError(
                    f"{type(self._marginal).__name__} has no canonical "
                    "transform for a Leja sequence"
                )
            self._transform = pair.transform

        user_bounds = get_bounds_from_marginal(self._marginal, self._eps)
        # The orthonormal polynomial, and so the Christoffel weight built
        # from it, lives on the canonical domain, and
        # _user_domain_quad_rule maps the sequence out of it. The search
        # must therefore run over canonical bounds: searching user bounds
        # and then mapping applies the transform twice, which squeezes
        # the points into part of the domain (U[0,1] -> [0.5, 1]) or off
        # it entirely (U[2,4] -> [5, 7]).
        bounds_array = self._transform.map_to_canonical(
            self._bkd.asarray([[user_bounds[0], user_bounds[1]]])
        )
        bounds = (
            float(bounds_array[0, 0]),
            float(bounds_array[0, 1]),
        )

        def create() -> LejaSequence1DProtocol[Array]:
            # Leja sequence in the canonical domain
            return LejaSequence1D(
                self._bkd,
                poly,
                self._weighting,
                bounds,
                self._optimizer,
                objective_class=self._objective_class,
            )

        key = self._sequence_key(key_poly, bounds)
        if key is None:
            self._leja_seq = create()
        else:
            self._leja_seq = self._cache.get_or_create(key, create)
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
            f"weighting={type(self._weighting).__name__})"
        )


class ClenshawCurtisLagrangeFactory(Generic[Array]):
    """Factory that creates Lagrange basis with Clenshaw-Curtis quadrature.

    Clenshaw-Curtis points are nested: points at level l are a subset of
    points at level l+1. This makes them ideal for adaptive sparse grids
    where the hierarchical surplus should be stable.

    Important: Requires a compatible growth rule for proper nesting.
    Use ClenshawCurtisGrowthRule which gives n = 2^l + 1 points at level l
    (with level 0 giving 1 point).

    Parameters
    ----------
    marginal : MarginalProtocol
        Univariate marginal distribution.
    bkd : Backend[Array]
        Computational backend.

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

    def __init__(self, marginal: MarginalProtocol[Array], bkd: Backend[Array]) -> None:
        self._marginal = marginal
        self._bkd = bkd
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
            self._transform = get_transform_from_marginal(self._marginal, self._bkd)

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
    "GaussLagrangeFactory",
    "LejaLagrangeFactory",
    "LejaSequenceCache",
    "ClenshawCurtisLagrangeFactory",
    "PiecewiseFactory",
    "PrebuiltBasisFactory",
    "get_bounds_from_marginal",
    "get_transform_from_marginal",  # Re-exported from transforms module
]
