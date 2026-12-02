"""Tests for the numeric recurrences and their integrators.

Extending rows a recurrence already holds must give the rows computing
them at once would, and cost only the new rows' integrals. The
predictor-corrector rows are checked against an independent integrator
(SciPy ``quad``) and a closed-form family (Jacobi), and a measure with
too few finite moments must raise rather than return wrong rows.
"""

import math
import pickle
from typing import Callable, Generic, List

import pytest
from scipy import integrate, stats

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    ContinuousMeasureProtocol,
    ContinuousNumericOrthonormalPolynomial1D,
    GaussLegendreIntegrator,
    IntegratorProtocol,
    NonConvergentIntegralError,
    PredictorCorrectorRecurrence,
    UnboundedIntegrator,
)
from pyapprox.polynomials.univariate.globalpoly.discrete import (
    krawtchouk_recurrence,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import JacobiPolynomial1D
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    StieltjesRecurrence,
    stieltjes_recursion,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    UnboundedAffineTransform1D,
)
from pyapprox.probability.univariate import BetaMarginal, GammaMarginal
from pyapprox.probability.univariate.scipy_continuous import ScipyContinuousMarginal
from pyapprox.util.backends.protocols import Array, Backend


class _CountingIntegrator(Generic[Array]):
    """Delegates to another integrator and counts its calls."""

    def __init__(self, integrator: IntegratorProtocol[Array]) -> None:
        self._integrator = integrator
        self._ncalls = 0

    def ncalls(self) -> int:
        return self._ncalls

    def integrate(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        self._ncalls += 1
        return self._integrator.integrate(integrand, lower, upper)


class _QuadIntegrator(Generic[Array]):
    """SciPy adaptive quadrature, independent of the Gauss-Legendre rules."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def integrate(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        def scalar(x: float) -> float:
            return self._bkd.to_float(integrand(self._bkd.asarray([[x]]))[0])

        value: float = integrate.quad(
            scalar, lower, upper, epsabs=1e-13, epsrel=1e-13, limit=200
        )[0]
        return value


def _canonical_beta(bkd: Backend[Array]) -> ContinuousMeasureProtocol[Array]:
    """Beta(2, 5) on [0, 1] mapped onto [-1, 1]."""
    return AffineImageMeasure(
        BetaMarginal(2.0, 5.0, bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
    )


def _canonical_gamma(bkd: Backend[Array]) -> ContinuousMeasureProtocol[Array]:
    """Gamma(3, 1) centered on its mean and scaled by its deviation."""
    return AffineImageMeasure(
        GammaMarginal(3.0, 1.0, bkd=bkd),
        UnboundedAffineTransform1D(bkd, 3.0, math.sqrt(3.0)),
    )


def _default_integrator(
    measure: ContinuousMeasureProtocol[Array], bkd: Backend[Array]
) -> IntegratorProtocol[Array]:
    if measure.is_bounded():
        return GaussLegendreIntegrator(bkd)
    return UnboundedIntegrator(bkd, npoints=100)


_MEASURES = {"beta": _canonical_beta, "gamma": _canonical_gamma}


class TestPredictorCorrectorExtension:
    @pytest.mark.parametrize("name", ["beta", "gamma"])
    def test_extending_is_bit_identical(self, bkd: Backend[Array], name: str) -> None:
        measure = _MEASURES[name](bkd)
        recurrence = PredictorCorrectorRecurrence(
            measure, _default_integrator(measure, bkd), bkd
        )
        at_once = recurrence.extend(None, 10)
        extended = recurrence.extend(
            recurrence.extend(recurrence.extend(None, 3), 6), 10
        )
        bkd.assert_allclose(extended, at_once, rtol=0.0, atol=0.0)

    def test_extending_costs_only_new_rows(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        measure = _canonical_beta(bkd)
        counter = _CountingIntegrator(GaussLegendreIntegrator(bkd))
        recurrence = PredictorCorrectorRecurrence(measure, counter, bkd)
        ab = recurrence.extend(None, 6)
        before = counter.ncalls()
        recurrence.extend(ab, 10)
        # b_6, then (a_6, b_7), (a_7, b_8), (a_8, b_9), then a_9: a_5 is
        # final in the held rows and b_10 is not needed.
        assert counter.ncalls() - before == 8

    def test_shrinking_costs_nothing(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        counter = _CountingIntegrator(GaussLegendreIntegrator(bkd))
        recurrence = PredictorCorrectorRecurrence(_canonical_beta(bkd), counter, bkd)
        ab = recurrence.extend(None, 6)
        before = counter.ncalls()
        bkd.assert_allclose(recurrence.extend(ab, 4), ab[:4], rtol=0.0, atol=0.0)
        assert counter.ncalls() == before

    @pytest.mark.parametrize("name", ["beta", "gamma"])
    def test_quad_integrator_matches_default(
        self, numpy_bkd: Backend[Array], name: str
    ) -> None:
        bkd = numpy_bkd
        measure = _MEASURES[name](bkd)
        default = PredictorCorrectorRecurrence(
            measure, _default_integrator(measure, bkd), bkd
        ).extend(None, 8)
        quad = PredictorCorrectorRecurrence(measure, _QuadIntegrator(bkd), bkd).extend(
            None, 8
        )
        bkd.assert_allclose(quad, default, rtol=1e-8, atol=1e-8)

    def test_canonical_beta_reproduces_jacobi(self, bkd: Backend[Array]) -> None:
        # Beta(2, 5) has density x (1 - x)^4; on [-1, 1] that is the Jacobi
        # weight (1 - t)^4 (1 + t)^1. The shift to [0.5, 1.5] must not
        # change the canonical rows.
        marginal = ScipyContinuousMarginal(stats.beta(2.0, 5.0, loc=0.5), bkd)
        measure = AffineImageMeasure(marginal, BoundedAffineTransform1D(bkd, 0.5, 1.5))
        poly = ContinuousNumericOrthonormalPolynomial1D(measure, bkd)
        poly.set_nterms(8)
        jacobi = JacobiPolynomial1D(4.0, 1.0, bkd)
        jacobi.set_nterms(8)
        bkd.assert_allclose(
            poly.recursion_coefficients(),
            jacobi.recursion_coefficients(),
            rtol=1e-6,
            atol=1e-6,
        )


class TestMomentLimits:
    def test_student_t_with_too_few_moments_raises(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        # nu = 5 has finite moments of order < 5 only; a_2 integrates
        # p_3 p_2, of degree 5, against the density.
        bkd = numpy_bkd
        measure = ScipyContinuousMarginal(stats.t(5.0), bkd)
        recurrence = PredictorCorrectorRecurrence(
            measure, UnboundedIntegrator(bkd), bkd
        )
        recurrence.extend(None, 2)
        with pytest.raises(ValueError, match="row 2 .*finite moments"):
            recurrence.extend(None, 3)

    def test_student_t_with_enough_moments_converges(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        nu = 30.0
        measure = ScipyContinuousMarginal(stats.t(nu), bkd)
        ab = PredictorCorrectorRecurrence(
            measure, UnboundedIntegrator(bkd), bkd
        ).extend(None, 3)
        # Symmetric: a_n = 0. Variance nu / (nu - 2) gives b_1, and the
        # fourth moment 3 nu^2 / ((nu - 2)(nu - 4)) gives b_2.
        var = nu / (nu - 2.0)
        m4 = 3.0 * nu**2 / ((nu - 2.0) * (nu - 4.0))
        expected_b = [1.0, math.sqrt(var), math.sqrt(m4 / var - var)]
        bkd.assert_allclose(ab[:, 0], bkd.zeros((3,)), atol=1e-7)
        bkd.assert_allclose(ab[:, 1], bkd.asarray(expected_b), rtol=1e-7)


class TestIntegrators:
    def test_gauss_legendre_rejects_infinite_bounds(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        integrator = GaussLegendreIntegrator(numpy_bkd)
        with pytest.raises(ValueError, match="finite bounds"):
            integrator.integrate(lambda x: x[0], 0.0, math.inf)

    def test_gauss_legendre_rejects_no_points(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="npoints"):
            GaussLegendreIntegrator(numpy_bkd, 0)

    def test_unbounded_rejects_finite_bounds(self, numpy_bkd: Backend[Array]) -> None:
        integrator = UnboundedIntegrator(numpy_bkd)
        with pytest.raises(ValueError, match="infinite bound"):
            integrator.integrate(lambda x: x[0], 0.0, 1.0)

    def test_unbounded_rejects_nonpositive_interval(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="interval_size"):
            UnboundedIntegrator(numpy_bkd, interval_size=0.0)

    def test_unbounded_integrates_slow_tail(self, bkd: Backend[Array]) -> None:
        # The Cauchy density's tails decay like 1/x^2; the integral is 1.
        integrator = UnboundedIntegrator(bkd)

        def cauchy(x: Array) -> Array:
            return 1.0 / (math.pi * (1.0 + x[0] ** 2))

        value = integrator.integrate(cauchy, -math.inf, math.inf)
        bkd.assert_allclose(bkd.asarray([value]), bkd.asarray([1.0]), rtol=1e-7)

    def test_unbounded_raises_on_divergent_tail(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        integrator = UnboundedIntegrator(numpy_bkd)

        def decays_like_inverse(x: Array) -> Array:
            return 1.0 / (1.0 + x[0])

        with pytest.raises(NonConvergentIntegralError):
            integrator.integrate(decays_like_inverse, 0.0, math.inf)

    def test_recurrence_rejects_non_integrator(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="IntegratorProtocol"):
            PredictorCorrectorRecurrence(
                _canonical_beta(numpy_bkd),
                object(),  # type: ignore[arg-type]
                numpy_bkd,
            )

    def test_recurrence_rejects_non_measure(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ContinuousMeasureProtocol"):
            PredictorCorrectorRecurrence(
                object(),  # type: ignore[arg-type]
                GaussLegendreIntegrator(numpy_bkd),
                numpy_bkd,
            )


def _binomial(bkd: Backend[Array], n_trials: int, p: float) -> List[Array]:
    """Support and masses of Binomial(n_trials, p)."""
    masses = [
        math.comb(n_trials, k) * p**k * (1.0 - p) ** (n_trials - k)
        for k in range(n_trials + 1)
    ]
    return [bkd.arange(n_trials + 1, dtype=bkd.real_dtype()), bkd.asarray(masses)]


class TestStieltjesExtension:
    def test_extending_matches_at_once(self, bkd: Backend[Array]) -> None:
        samples, weights = _binomial(bkd, 12, 0.3)
        recurrence = StieltjesRecurrence(samples, weights, bkd)
        at_once = recurrence.extend(None, 10)
        extended = recurrence.extend(
            recurrence.extend(recurrence.extend(None, 3), 6), 10
        )
        bkd.assert_allclose(extended, at_once, rtol=1e-14, atol=1e-14)
        bkd.assert_allclose(
            stieltjes_recursion(samples, weights, 10, bkd), at_once, rtol=0.0, atol=0.0
        )

    def test_binomial_matches_krawtchouk(self, bkd: Backend[Array]) -> None:
        samples, weights = _binomial(bkd, 12, 0.3)
        rows = StieltjesRecurrence(samples, weights, bkd).extend(None, 10)
        expected = krawtchouk_recurrence(10, 12, bkd.asarray(0.3), bkd)
        bkd.assert_allclose(rows, expected, rtol=1e-12, atol=1e-12)

    def test_too_many_terms_raises(self, bkd: Backend[Array]) -> None:
        samples, weights = _binomial(bkd, 4, 0.5)
        recurrence = StieltjesRecurrence(samples, weights, bkd)
        with pytest.raises(ValueError, match="Cannot compute 6 terms"):
            recurrence.extend(recurrence.extend(None, 3), 6)

    def test_rejects_mismatched_weights(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="equal length"):
            StieltjesRecurrence(bkd.zeros((4,)), bkd.ones((3,)), bkd)


class TestPickle:
    def test_recurrences_pickle(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        measure = _canonical_beta(bkd)
        continuous = PredictorCorrectorRecurrence(
            measure, GaussLegendreIntegrator(bkd), bkd
        )
        restored = pickle.loads(pickle.dumps(continuous))
        bkd.assert_allclose(
            restored.extend(None, 5), continuous.extend(None, 5), rtol=0.0, atol=0.0
        )
        samples, weights = _binomial(bkd, 6, 0.4)
        discrete = StieltjesRecurrence(samples, weights, bkd)
        restored_discrete = pickle.loads(pickle.dumps(discrete))
        bkd.assert_allclose(
            restored_discrete.extend(None, 5),
            discrete.extend(None, 5),
            rtol=0.0,
            atol=0.0,
        )

    def test_polynomial_pickles(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        poly = ContinuousNumericOrthonormalPolynomial1D(_canonical_gamma(bkd), bkd)
        poly.set_nterms(4)
        restored = pickle.loads(pickle.dumps(poly))
        bkd.assert_allclose(
            restored.recursion_coefficients(),
            poly.recursion_coefficients(),
            rtol=0.0,
            atol=0.0,
        )
