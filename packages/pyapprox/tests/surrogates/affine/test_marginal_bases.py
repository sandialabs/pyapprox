"""Tests for pairing marginals with orthonormal polynomials.

Every pairing is checked two independent ways:

1. **Recurrence.** The exact family's recursion coefficients equal a
   numeric recurrence computed from the marginal alone: Lanczos on the
   probability masses of a discrete marginal, the predictor-corrector on
   the pdf of a continuous one (mapped through the pairing's affine
   transform). A wrong family or wrong parameter mapping fails here.
2. **Moments.** The Gauss rule of the physical-domain basis reproduces
   the marginal's own mean and variance, which the distribution computes
   without any polynomial.
"""

import importlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from scipy import stats

from pyapprox._moved import MOVED
from pyapprox.polynomials.univariate.globalpoly import (
    ContinuousNumericOrthonormalPolynomial1D,
    DiscreteNumericOrthonormalPolynomial1D,
    HahnPolynomial1D,
    KrawtchoukPolynomial1D,
)
from pyapprox.polynomials.univariate.transformed import (
    NativeBasis1D,
    TransformedBasis1D,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    IdentityTransform1D,
)
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.discrete import (
    CustomDiscreteMarginal,
    DiscreteChebyshevMarginal,
)
from pyapprox.probability.univariate.gamma import GammaMarginal
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.probability.univariate.scipy_continuous import (
    ScipyContinuousMarginal,
)
from pyapprox.probability.univariate.scipy_discrete import ScipyDiscreteMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.surrogates.affine import marginal_bases
from pyapprox.surrogates.affine.marginal_bases import (
    create_basis_1d,
    exact_polynomial_for_marginal,
    polynomial_for_marginal,
    transform_for_marginal,
)
from pyapprox.util.backends.protocols import Array, Backend

_Factory = Callable[[Backend[Array]], MarginalProtocol[Array]]

# Precise integration for the unbounded numeric recurrences.
_UNBOUNDED_OPTIONS: Dict[str, Any] = {
    "interval_size": 0.5,
    "atol": 1e-15,
    "rtol": 1e-15,
    "maxinner_iters": 30,
}

# (name, factory, expected polynomial class or None for "not Lanczos")
_DISCRETE: List[Tuple[str, _Factory[Any]]] = [
    ("poisson(4)", lambda bkd: ScipyDiscreteMarginal(stats.poisson(4.0), bkd)),
    ("binom(10, 0.3)", lambda bkd: ScipyDiscreteMarginal(stats.binom(10, 0.3), bkd)),
    (
        "betabinom(8, 2, 3)",
        lambda bkd: ScipyDiscreteMarginal(stats.betabinom(8, 2.0, 3.0), bkd),
    ),
    (
        "hypergeom(20, 9, 6)",
        lambda bkd: ScipyDiscreteMarginal(stats.hypergeom(20, 9, 6), bkd),
    ),
    ("DiscreteChebyshevMarginal(7)", lambda bkd: DiscreteChebyshevMarginal(7, bkd)),
    (
        "custom discrete",
        lambda bkd: CustomDiscreteMarginal(
            bkd.asarray([0.0, 1.0, 3.0, 4.0, 7.0]),
            bkd.asarray([0.1, 0.3, 0.2, 0.25, 0.15]),
            bkd,
        ),
    ),
]

_BOUNDED: List[Tuple[str, _Factory[Any]]] = [
    ("uniform(-2, 3)", lambda bkd: UniformMarginal(-2.0, 3.0, bkd)),
    ("beta(2, 5) on [0.5, 1.5]", lambda bkd: BetaMarginal(2.0, 5.0, bkd, 0.5, 1.5)),
]

_UNBOUNDED: List[Tuple[str, _Factory[Any]]] = [
    ("gaussian(1, 2)", lambda bkd: GaussianMarginal(1.0, 2.0, bkd)),
    ("gamma(3, 2)", lambda bkd: GammaMarginal(3.0, 2.0, bkd=bkd)),
]


def _ids(cases: List[Tuple[str, Any]]) -> List[str]:
    return [name for name, _ in cases]


def _exact(
    marginal: MarginalProtocol[Array], bkd: Backend[Array]
) -> marginal_bases.MarginalPolynomial[Array]:
    pairing = exact_polynomial_for_marginal(marginal, bkd)
    assert pairing is not None
    return pairing


class TestRecurrenceMatchesNumeric:
    """The exact family equals a numeric recurrence of the same marginal."""

    @pytest.mark.parametrize("name, factory", _DISCRETE, ids=_ids(_DISCRETE))
    def test_discrete_matches_lanczos(
        self, bkd: Backend[Array], name: str, factory: _Factory[Array]
    ) -> None:
        marginal = factory(bkd)
        pairing = _exact(marginal, bkd)
        assert pairing.transform is None
        if name == "poisson(4)":
            # probability_masses truncates the infinite tail (a 2e-6
            # change in the recurrence); 60 points leave below 1e-30.
            support = list(range(60))
            xk = bkd.asarray([float(k) for k in support])
            pk = bkd.asarray([float(stats.poisson(4.0).pmf(k)) for k in support])
        else:
            xk, pk = marginal.probability_masses()  # type: ignore[attr-defined]
        lanczos = DiscreteNumericOrthonormalPolynomial1D(bkd, xk, pk)
        bkd.assert_allclose(
            pairing.polynomial._get_recursion_coefficients(5),
            lanczos._get_recursion_coefficients(5),
            rtol=1e-10,
            atol=1e-12,
        )

    @pytest.mark.parametrize("name, factory", _BOUNDED, ids=_ids(_BOUNDED))
    def test_bounded_matches_numeric_pdf(
        self, bkd: Backend[Array], name: str, factory: _Factory[Array]
    ) -> None:
        """Both live on [-1, 1], so the coefficients compare directly."""
        marginal = factory(bkd)
        numeric = ContinuousNumericOrthonormalPolynomial1D(marginal, bkd)
        bkd.assert_allclose(
            _exact(marginal, bkd).polynomial._get_recursion_coefficients(6),
            numeric._get_recursion_coefficients(6),
            rtol=1e-6,
            atol=1e-8,
        )

    @pytest.mark.parametrize("name, factory", _UNBOUNDED, ids=_ids(_UNBOUNDED))
    def test_unbounded_matches_numeric_pdf(
        self, bkd: Backend[Array], name: str, factory: _Factory[Array]
    ) -> None:
        """The numeric polynomial lives on the marginal's domain.

        Mapping the canonical recurrence through x = loc + scale * t gives
        a_n -> loc + scale a_n and b_n -> scale b_n (b_0 stays 1), with
        loc and scale read off the pairing's transform at t = 0 and 1.
        """
        marginal = factory(bkd)
        pairing = _exact(marginal, bkd)
        assert pairing.transform is not None
        ends = pairing.transform.map_from_canonical(bkd.asarray([[0.0, 1.0]]))
        loc, scale = ends[0, 0], ends[0, 1] - ends[0, 0]
        canonical = pairing.polynomial._get_recursion_coefficients(4)
        mapped_b = bkd.concatenate([canonical[:1, 1], scale * canonical[1:, 1]])
        numeric = ContinuousNumericOrthonormalPolynomial1D(
            marginal, bkd, nquad_points=200, integrator_options=_UNBOUNDED_OPTIONS
        )
        physical = numeric._get_recursion_coefficients(4)
        # a_n of the Hermite case is zero up to the integrator's 1e-5.
        bkd.assert_allclose(
            physical[:, 0], loc + scale * canonical[:, 0], rtol=1e-6, atol=1e-5
        )
        bkd.assert_allclose(physical[:, 1], mapped_b, rtol=1e-6)


class TestGaussRuleMoments:
    """The basis's Gauss rule reproduces the marginal's mean and variance."""

    _ALL = _DISCRETE + _BOUNDED + _UNBOUNDED

    @pytest.mark.parametrize("name, factory", _ALL, ids=_ids(_ALL))
    def test_mean_and_variance(
        self, bkd: Backend[Array], name: str, factory: _Factory[Array]
    ) -> None:
        marginal = factory(bkd)
        basis = create_basis_1d(marginal, bkd)
        basis.set_nterms(4)
        points, weights = basis.gauss_quadrature_rule(4)
        first = bkd.dot(points, weights)[0]
        second = bkd.dot(points**2, weights)[0]
        mean = bkd.asarray([marginal.mean_value()])  # type: ignore[attr-defined]
        std = marginal.std()  # type: ignore[attr-defined]
        bkd.assert_allclose(first, mean, rtol=1e-12, atol=1e-13)
        bkd.assert_allclose(second - first**2, bkd.asarray([std**2]), rtol=1e-11)

    def test_uniform_three_point_nodes(self, bkd: Backend[Array]) -> None:
        """Gauss-Legendre on [-2, 3]: 0.5 and 0.5 +- 2.5 sqrt(3/5)."""
        basis = create_basis_1d(UniformMarginal(-2.0, 3.0, bkd), bkd)
        basis.set_nterms(3)
        points, weights = basis.gauss_quadrature_rule(3)
        half_width = 2.5 * (3.0 / 5.0) ** 0.5
        bkd.assert_allclose(
            points, bkd.asarray([[0.5 - half_width, 0.5, 0.5 + half_width]])
        )
        bkd.assert_allclose(
            weights, bkd.asarray([[5.0 / 18.0], [8.0 / 18.0], [5.0 / 18.0]])
        )


class TestPairingChoice:
    """Which polynomial and map each kind of marginal gets."""

    @pytest.mark.parametrize(
        "factory, expected",
        [
            (
                lambda bkd: ScipyDiscreteMarginal(stats.binom(10, 0.3), bkd),
                KrawtchoukPolynomial1D,
            ),
            (
                lambda bkd: ScipyDiscreteMarginal(stats.betabinom(8, 2.0, 3.0), bkd),
                HahnPolynomial1D,
            ),
            (
                lambda bkd: ScipyDiscreteMarginal(stats.hypergeom(20, 9, 6), bkd),
                HahnPolynomial1D,
            ),
        ],
    )
    def test_closed_form_discrete_families(
        self, numpy_bkd: Backend[Array], factory: _Factory[Array], expected: type
    ) -> None:
        pairing = _exact(factory(numpy_bkd), numpy_bkd)
        assert isinstance(pairing.polynomial, expected)

    @pytest.mark.parametrize(
        "factory",
        [
            # Shifted support: the closed forms live on {0, 1, ...}.
            lambda bkd: ScipyDiscreteMarginal(stats.binom(10, 0.3, loc=2), bkd),
            # Fewer successes than draws truncates the support.
            lambda bkd: ScipyDiscreteMarginal(stats.hypergeom(20, 3, 6), bkd),
        ],
        ids=["shifted binom", "truncated hypergeom"],
    )
    def test_other_discrete_get_lanczos(
        self, numpy_bkd: Backend[Array], factory: _Factory[Array]
    ) -> None:
        pairing = _exact(factory(numpy_bkd), numpy_bkd)
        assert isinstance(pairing.polynomial, DiscreteNumericOrthonormalPolynomial1D)

    def test_bounded_custom_marginal_uses_numeric_fallback(
        self, bkd: Backend[Array]
    ) -> None:
        marginal = ScipyContinuousMarginal(stats.truncnorm(-1.0, 2.0), bkd)
        assert exact_polynomial_for_marginal(marginal, bkd) is None
        pairing = polynomial_for_marginal(marginal, bkd)
        assert isinstance(pairing.transform, BoundedAffineTransform1D)
        assert isinstance(create_basis_1d(marginal, bkd), TransformedBasis1D)
        # Orthonormal under its own Gauss rule in the physical domain.
        basis = create_basis_1d(marginal, bkd)
        basis.set_nterms(8)
        points, weights = basis.gauss_quadrature_rule(8)
        values = basis(points)[:, :5]
        gram = bkd.dot(values.T, weights * values)
        bkd.assert_allclose(gram, bkd.eye(5), atol=1e-8)

    def test_unbounded_custom_marginal_is_native(self, bkd: Backend[Array]) -> None:
        marginal = ScipyContinuousMarginal(stats.logistic(), bkd)
        assert exact_polynomial_for_marginal(marginal, bkd) is None
        assert polynomial_for_marginal(marginal, bkd).transform is None
        assert isinstance(create_basis_1d(marginal, bkd), NativeBasis1D)
        with pytest.raises(ValueError, match="Cannot determine transform"):
            transform_for_marginal(marginal, bkd)

    def test_discrete_transform_is_identity(self, numpy_bkd: Backend[Array]) -> None:
        marginal = ScipyDiscreteMarginal(stats.poisson(4.0), numpy_bkd)
        transform = transform_for_marginal(marginal, numpy_bkd)
        assert isinstance(transform, IdentityTransform1D)

    def test_rejects_marginal_without_measure(self, numpy_bkd: Backend[Array]) -> None:
        class _OnlyRvs:
            def rvs(self, nsamples: int) -> Optional[Array]:
                return None

        with pytest.raises(ValueError, match="Cannot determine basis"):
            polynomial_for_marginal(_OnlyRvs(), numpy_bkd)  # type: ignore[arg-type]


class TestOldModulePath:
    """The factory's old module paths resolve to this module object.

    The paths come from the alias table: the entry naming this module,
    and that entry's own old path under the earlier directory move, which
    reaches this module through two aliases.
    """

    @staticmethod
    def _old_paths() -> List[str]:
        direct = next(
            old for old, new in MOVED.items() if new == marginal_bases.__name__
        )
        chained = [
            old + direct[len(new) :]
            for old, new in MOVED.items()
            if direct.startswith(new + ".")
        ]
        assert chained, "expected the factory's directory to have moved before"
        return [direct, *chained]

    @pytest.mark.filterwarnings("ignore::DeprecationWarning")
    def test_alias_is_same_module(self) -> None:
        # The finder warns once per prefix per process, so whether this
        # import warns depends on test order; only the identity is checked.
        for old in self._old_paths():
            assert importlib.import_module(old) is marginal_bases
