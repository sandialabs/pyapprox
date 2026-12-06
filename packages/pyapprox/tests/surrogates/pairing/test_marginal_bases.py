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
import math
from typing import Any, Callable, List, Optional, Tuple

import pytest
from scipy import stats

from pyapprox._moved import MOVED
from pyapprox.polynomials.univariate.globalpoly import (
    CharlierPolynomial1D,
    ContinuousNumericOrthonormalPolynomial1D,
    DiscreteNumericOrthonormalPolynomial1D,
    HahnPolynomial1D,
    KrawtchoukPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    PredictorCorrectorRecurrence,
    UnboundedIntegrator,
)
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    LatticeStieltjesRecurrence,
    stieltjes_recursion,
)
from pyapprox.polynomials.univariate.transformed import TransformedBasis1D
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    IdentityTransform1D,
    UnboundedAffineTransform1D,
)
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.discrete import (
    CustomDiscreteMarginal,
    DiscreteChebyshevMarginal,
)
from pyapprox.probability.univariate.gamma import GammaMarginal
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.probability.univariate.sas_normal import SASNormalMarginal
from pyapprox.probability.univariate.scipy_continuous import (
    ScipyContinuousMarginal,
)
from pyapprox.probability.univariate.scipy_discrete import ScipyDiscreteMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.surrogates.affine import marginal_bases
from pyapprox.surrogates.pairing.marginal_bases import (
    create_basis_1d,
    exact_polynomial_for_marginal,
    polynomial_for_marginal,
    transform_for_marginal,
)
from pyapprox.util.backends.protocols import Array, Backend

_Factory = Callable[[Backend[Array]], MarginalProtocol[Array]]


def _tight_unbounded(bkd: Backend[Array]) -> UnboundedIntegrator[Array]:
    """Precise integration for the unbounded numeric recurrences."""
    return UnboundedIntegrator(
        bkd, npoints=200, interval_size=0.5, atol=1e-15, rtol=1e-15
    )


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
        """Injecting the exact family's transform gives the numeric
        polynomial of the same canonical measure."""
        marginal = factory(bkd)
        exact = _exact(marginal, bkd)
        numeric = polynomial_for_marginal(marginal, bkd, transform=exact.transform)
        assert numeric.transform is exact.transform
        bkd.assert_allclose(
            exact.polynomial._get_recursion_coefficients(6),
            numeric.polynomial._get_recursion_coefficients(6),
            rtol=1e-6,
            atol=1e-8,
        )

    @pytest.mark.parametrize("name, factory", _UNBOUNDED, ids=_ids(_UNBOUNDED))
    def test_unbounded_matches_numeric_pdf(
        self, bkd: Backend[Array], name: str, factory: _Factory[Array]
    ) -> None:
        """The canonical image under the exact family's transform has the
        family's coefficients."""
        marginal = factory(bkd)
        pairing = _exact(marginal, bkd)
        assert pairing.transform is not None
        numeric = ContinuousNumericOrthonormalPolynomial1D(
            AffineImageMeasure(marginal, pairing.transform),
            bkd,
            integrator=_tight_unbounded(bkd),
        )
        canonical = pairing.polynomial._get_recursion_coefficients(4)
        numeric_ab = numeric._get_recursion_coefficients(4)
        # a_n of the Hermite case is zero up to the integrator's 1e-5.
        bkd.assert_allclose(numeric_ab[:, 0], canonical[:, 0], rtol=1e-6, atol=1e-5)
        bkd.assert_allclose(numeric_ab[:, 1], canonical[:, 1], rtol=1e-6)


class TestShiftedDiscrete:
    """A SciPy discrete marginal with loc != 0 is its closed-form family
    on {0, 1, ...} composed with the shift x = loc + t."""

    def test_shifted_marginals_get_family_and_shift(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        binom = _exact(ScipyDiscreteMarginal(stats.binom(10, 0.3, loc=2), bkd), bkd)
        assert isinstance(binom.polynomial, KrawtchoukPolynomial1D)
        poisson = _exact(ScipyDiscreteMarginal(stats.poisson(4.0, loc=-3), bkd), bkd)
        assert isinstance(poisson.polynomial, CharlierPolynomial1D)
        for pairing, loc in ((binom, 2.0), (poisson, -3.0)):
            assert isinstance(pairing.transform, UnboundedAffineTransform1D)
            bkd.assert_allclose(
                pairing.transform.map_to_canonical(bkd.asarray([[loc, loc + 1.0]])),
                bkd.asarray([[0.0, 1.0]]),
            )

    @pytest.mark.parametrize(
        "rv, support",
        [
            (stats.binom(10, 0.3, loc=2), range(11)),
            # 60 points of Poisson(4) leave a tail below 1e-30
            (stats.poisson(4.0, loc=-3), range(60)),
        ],
        ids=["binom(10, 0.3, loc=2)", "poisson(4, loc=-3)"],
    )
    def test_rows_after_shift_equal_stieltjes_on_shifted_masses(
        self, bkd: Backend[Array], rv: Any, support: range
    ) -> None:
        """Shifting the measure by loc adds loc to every a_n."""
        loc = float(rv.kwds["loc"])
        pairing = _exact(ScipyDiscreteMarginal(rv, bkd), bkd)
        canonical = pairing.polynomial._get_recursion_coefficients(5)
        xk = bkd.asarray([loc + k for k in support])
        pk = bkd.asarray([float(rv.pmf(loc + k)) for k in support])
        bkd.assert_allclose(
            stieltjes_recursion(xk, pk, 5, bkd),
            bkd.stack([canonical[:, 0] + loc, canonical[:, 1]], axis=1),
            rtol=1e-10,
            atol=1e-12,
        )

    def test_full_binomial_rule_is_the_shifted_distribution(
        self, bkd: Backend[Array]
    ) -> None:
        rv = stats.binom(10, 0.3, loc=2)
        basis = create_basis_1d(ScipyDiscreteMarginal(rv, bkd), bkd)
        basis.set_nterms(11)
        points, weights = basis.gauss_quadrature_rule(11)
        bkd.assert_allclose(
            points, bkd.asarray([[2.0 + k for k in range(11)]]), atol=1e-10
        )
        bkd.assert_allclose(
            weights[:, 0],
            bkd.asarray([float(rv.pmf(2 + k)) for k in range(11)]),
            rtol=1e-8,
            atol=1e-14,
        )

    def test_shifted_poisson_rule_matches_moments(self, bkd: Backend[Array]) -> None:
        """A 3-point Gauss rule is exact to degree 5."""
        rv = stats.poisson(4.0, loc=-3)
        basis = create_basis_1d(ScipyDiscreteMarginal(rv, bkd), bkd)
        basis.set_nterms(3)
        points, weights = basis.gauss_quadrature_rule(3)
        bkd.assert_allclose(
            bkd.stack([bkd.dot(points**k, weights)[0, 0] for k in range(1, 6)]),
            bkd.asarray([float(rv.moment(k)) for k in range(1, 6)]),
            rtol=1e-12,
        )


class TestInfiniteDiscreteSupport:
    """An infinite-support SciPy marginal with no closed form gets the
    lattice recurrence, truncated where the rows requested settle."""

    def test_negative_binomial_gets_lattice_recurrence(
        self, bkd: Backend[Array]
    ) -> None:
        rv = stats.nbinom(3.0, 0.4)
        pairing = _exact(ScipyDiscreteMarginal(rv, bkd), bkd)
        assert pairing.transform is None
        assert isinstance(pairing.polynomial.recurrence(), LatticeStieltjesRecurrence)
        # A 4-point Gauss rule is exact to degree 7
        basis = create_basis_1d(ScipyDiscreteMarginal(rv, bkd), bkd)
        basis.set_nterms(4)
        points, weights = basis.gauss_quadrature_rule(4)
        bkd.assert_allclose(
            bkd.stack([bkd.dot(points**k, weights)[0, 0] for k in range(1, 8)]),
            bkd.asarray([float(rv.moment(k)) for k in range(1, 8)]),
            rtol=1e-10,
        )

    def test_masses_of_infinite_support_raise(self, numpy_bkd: Backend[Array]) -> None:
        marginal = ScipyDiscreteMarginal(stats.poisson(4.0), numpy_bkd)
        with pytest.raises(ValueError, match="infinite support"):
            marginal.probability_masses()

    def test_full_interval_is_the_support(self, numpy_bkd: Backend[Array]) -> None:
        """SciPy's own interval(1) starts one below the support."""
        bkd = numpy_bkd
        binom = ScipyDiscreteMarginal(stats.binom(5, 0.3), bkd)
        bkd.assert_allclose(binom.interval(1.0), bkd.asarray([[0.0, 5.0]]))
        geom = ScipyDiscreteMarginal(stats.geom(0.3), bkd)
        bkd.assert_allclose(geom.interval(1.0), bkd.asarray([[1.0, math.inf]]))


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
            # Fewer successes than draws truncates the support.
            lambda bkd: ScipyDiscreteMarginal(stats.hypergeom(20, 3, 6), bkd),
        ],
        ids=["truncated hypergeom"],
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

    def test_sas_normal_gets_numeric_fallback(self, bkd: Backend[Array]) -> None:
        """The Gauss rule of its basis has the mean and variance that
        integrating its pdf gives."""
        from scipy import integrate

        marginal = SASNormalMarginal(1.0, 2.0, 0.5, 1.5, bkd)
        pairing = polynomial_for_marginal(marginal, bkd)
        assert isinstance(pairing.transform, UnboundedAffineTransform1D)
        basis = create_basis_1d(marginal, bkd)
        basis.set_nterms(8)
        points, weights = basis.gauss_quadrature_rule(8)

        def moment(power: int) -> float:
            def integrand(x: float) -> float:
                pdf = marginal.pdf(bkd.asarray([[x]]))
                return float(x**power * bkd.to_float(pdf[0, 0]))

            value, _ = integrate.quad(integrand, -math.inf, math.inf, epsabs=1e-13)
            return float(value)

        mean, second = moment(1), moment(2)
        first = bkd.dot(points, weights)[0, 0]
        bkd.assert_allclose(
            bkd.stack([first, bkd.dot(points**2, weights)[0, 0] - first**2]),
            bkd.asarray([mean, second - mean**2]),
            rtol=1e-8,
        )

    def test_unbounded_custom_marginal_is_canonical(self, bkd: Backend[Array]) -> None:
        """An unbounded custom marginal is standardized like a bounded one
        is mapped onto [-1, 1], so it gets a transform and a Gauss rule."""
        marginal = ScipyContinuousMarginal(stats.logistic(loc=3.0, scale=2.0), bkd)
        assert exact_polynomial_for_marginal(marginal, bkd) is None
        pairing = polynomial_for_marginal(marginal, bkd)
        assert isinstance(pairing.transform, UnboundedAffineTransform1D)
        assert isinstance(
            transform_for_marginal(marginal, bkd), UnboundedAffineTransform1D
        )
        basis = create_basis_1d(marginal, bkd)
        assert isinstance(basis, TransformedBasis1D)
        basis.set_nterms(6)
        points, weights = basis.gauss_quadrature_rule(6)
        values = basis(points)[:, :4]
        bkd.assert_allclose(bkd.dot(values.T, weights * values), bkd.eye(4), atol=1e-7)

    def test_injected_transform_maps_density_and_samples(
        self, bkd: Backend[Array]
    ) -> None:
        """One transform object reaches both the density and the pair."""
        marginal = ScipyContinuousMarginal(stats.logistic(loc=3.0, scale=2.0), bkd)
        transform = UnboundedAffineTransform1D(bkd, 3.0, 2.0)
        pairing = polynomial_for_marginal(marginal, bkd, transform=transform)
        assert pairing.transform is transform
        recurrence = pairing.polynomial.recurrence()
        assert isinstance(recurrence, PredictorCorrectorRecurrence)
        measure = recurrence.measure()
        assert isinstance(measure, AffineImageMeasure)
        assert measure.transform() is transform

    def test_canonical_rows_do_not_depend_on_scale(self, bkd: Backend[Array]) -> None:
        """Gamma(3) with scale 1 and 1000 have the same canonical image."""
        rows = [
            polynomial_for_marginal(
                ScipyContinuousMarginal(stats.gamma(3.0, scale=scale), bkd), bkd
            ).polynomial._get_recursion_coefficients(5)
            for scale in (1.0, 1000.0)
        ]
        bkd.assert_allclose(rows[1], rows[0], rtol=1e-8, atol=1e-8)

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
