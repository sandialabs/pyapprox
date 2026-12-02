"""Tests for ContinuousNumericOrthonormalPolynomial1D.

The polynomial lives on its measure's own domain. A marginal is passed as
its canonical image, ``AffineImageMeasure(marginal, transform)``, with
the transform from ``canonical_transform``, and samples are mapped with
the same transform. Tests verify:
1. Orthonormality for various continuous marginal distributions
2. MC orthonormality convergence rate is approximately O(N^{-1})
3. Agreement with the closed-form families where one exists
"""

import math
from typing import Generic, List, Protocol, Tuple

import numpy as np
import pytest
from scipy import stats

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    ContinuousMeasureProtocol,
    ContinuousNumericOrthonormalPolynomial1D,
    UnboundedIntegrator,
)
from pyapprox.polynomials.univariate.globalpoly.hermite import HermitePolynomial1D
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    JacobiPolynomial1D,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.laguerre import (
    LaguerrePolynomial1D,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    Univariate1DTransformProtocol,
)
from pyapprox.probability.univariate import (
    BetaMarginal,
    GammaMarginal,
    GaussianMarginal,
    UniformMarginal,
)
from pyapprox.probability.univariate.scipy_continuous import ScipyContinuousMarginal
from pyapprox.surrogates.affine.marginal_bases import canonical_transform
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.markers import slow_test, slower_test


class _SampledMeasure(ContinuousMeasureProtocol[Array], Protocol[Array]):
    """A measure that can also draw samples."""

    def rvs(self, nsamples: int) -> Array: ...


def _bounded_marginals(
    bkd: Backend[Array],
) -> List[Tuple[str, _SampledMeasure[Array]]]:
    """Bounded continuous marginals, each with a name."""

    def scipy(rv: "stats.rv_frozen") -> _SampledMeasure[Array]:
        return ScipyContinuousMarginal(rv, bkd)

    return [
        ("Beta(3, 2) on [0, 1]", BetaMarginal(3.0, 2.0, bkd)),
        ("Beta(0.5, 0.5) on [0, 1]", BetaMarginal(0.5, 0.5, bkd)),
        ("Beta(2, 5) on [0, 1]", BetaMarginal(2.0, 5.0, bkd)),
        ("Beta(5, 2) on [0, 1]", BetaMarginal(5.0, 2.0, bkd)),
        ("Beta(10, 10) on [0, 1]", BetaMarginal(10.0, 10.0, bkd)),
        ("Beta(3, 2) on [0, 2]", scipy(stats.beta(3.0, 2.0, loc=0.0, scale=2.0))),
        ("Beta(3, 2) on [-1, 1]", scipy(stats.beta(3.0, 2.0, loc=-1.0, scale=2.0))),
        ("Beta(2, 3) on [5, 10]", scipy(stats.beta(2.0, 3.0, loc=5.0, scale=5.0))),
        ("Uniform[-1, 1]", UniformMarginal(-1.0, 1.0, bkd)),
        ("Uniform[0, 1]", UniformMarginal(0.0, 1.0, bkd)),
        ("Uniform[0, 2]", UniformMarginal(0.0, 2.0, bkd)),
        ("Uniform[-2, 3]", UniformMarginal(-2.0, 3.0, bkd)),
        ("Uniform[5, 10]", UniformMarginal(5.0, 10.0, bkd)),
        ("Arcsine on [0, 1]", scipy(stats.arcsine())),
        ("TruncNorm(0, 1) on [-2, 2]", scipy(stats.truncnorm(-2, 2, loc=0, scale=1))),
        (
            "TruncNorm(5, 2) on [0, 10]",
            scipy(stats.truncnorm(-2.5, 2.5, loc=5, scale=2)),
        ),
        ("Power-law a=2 on [0, 1]", scipy(stats.powerlaw(2.0))),
        ("Power-law a=0.5 on [0, 1]", scipy(stats.powerlaw(0.5))),
    ]


def _unbounded_marginals(
    bkd: Backend[Array],
) -> List[Tuple[str, ContinuousMeasureProtocol[Array]]]:
    """Unbounded continuous marginals, each with a name."""
    return [
        ("Gaussian(0, 1)", GaussianMarginal(0.0, 1.0, bkd)),
        ("Gaussian(5, 2)", GaussianMarginal(5.0, 2.0, bkd)),
        ("Gaussian(-3, 0.5)", GaussianMarginal(-3.0, 0.5, bkd)),
        ("Gamma(2, 1)", GammaMarginal(2.0, 1.0, bkd=bkd)),
        ("Gamma(3, 1)", GammaMarginal(3.0, 1.0, bkd=bkd)),
        ("Gamma(5, 1)", GammaMarginal(5.0, 1.0, bkd=bkd)),
        ("Gamma(2, 2)", GammaMarginal(2.0, 2.0, bkd=bkd)),
        ("Gamma(3, 0.5)", GammaMarginal(3.0, 0.5, bkd=bkd)),
    ]


def _tight_unbounded(bkd: Backend[Array]) -> UnboundedIntegrator[Array]:
    """An unbounded integrator tight enough for 1e-8 orthonormality."""
    return UnboundedIntegrator(
        bkd, npoints=100, interval_size=1.0, atol=1e-13, rtol=1e-13
    )


def _canonical_polynomial(
    marginal: ContinuousMeasureProtocol[Array],
    bkd: Backend[Array],
    nquad_points: int = 100,
    tight: bool = False,
) -> Tuple[
    ContinuousNumericOrthonormalPolynomial1D[Array],
    Univariate1DTransformProtocol[Array],
]:
    """The numeric polynomial of a marginal's canonical image, and its map."""
    transform = canonical_transform(marginal, bkd)
    integrator = None if not tight else _tight_unbounded(bkd)
    poly = ContinuousNumericOrthonormalPolynomial1D(
        AffineImageMeasure(marginal, transform), bkd, nquad_points, integrator
    )
    return poly, transform


class TestContinuousNumericOrthonormalPolynomial1D:
    def _mc_gramian(
        self,
        bkd: Backend[Array],
        poly: ContinuousNumericOrthonormalPolynomial1D[Array],
        transform: Univariate1DTransformProtocol[Array],
        marginal: _SampledMeasure[Array],
        nsamples: int,
    ) -> Array:
        """Monte Carlo estimate of E[p_i(X) p_j(X)] for X ~ marginal."""
        vals = poly(transform.map_to_canonical(marginal.rvs(nsamples)))
        return vals.T @ vals / nsamples

    @slow_test
    def test_bounded_marginals_mc_convergence(self, bkd: Backend[Array]) -> None:
        """MC orthonormality error decays like O(N^{-1}) for every case."""
        for name, marginal in _bounded_marginals(bkd):
            poly, transform = _canonical_polynomial(marginal, bkd)
            nterms = 5
            poly.set_nterms(nterms)
            np.random.seed(42)
            mse_values = []
            sample_sizes = [500, 1000, 2000]
            for nsamples in sample_sizes:
                trial_mses = []
                for _ in range(200):
                    diff = self._mc_gramian(
                        bkd, poly, transform, marginal, nsamples
                    ) - bkd.eye(nterms)
                    trial_mses.append(bkd.to_float(bkd.sum(diff * diff)) / nterms**2)
                mse_values.append(float(np.mean(trial_mses)))
            slope = float(np.polyfit(np.log(sample_sizes), np.log(mse_values), 1)[0])
            assert -1.15 < slope < -0.85, f"{name}: MC rate {slope:.3f}"

    @slower_test
    def test_unbounded_marginals_quadrature_orthonormality(
        self, bkd: Backend[Array]
    ) -> None:
        """Each canonical image's own Gauss rule makes its polynomials
        orthonormal (MC is impractical: the variance of p_n^2 grows)."""
        nterms = 5
        for _, marginal in _unbounded_marginals(bkd):
            poly, _ = _canonical_polynomial(marginal, bkd, tight=True)
            poly.set_nterms(nterms + 2)
            x_quad, w_quad = poly.gauss_quadrature_rule(nterms + 2)
            vals = poly(x_quad)[:, :nterms]
            bkd.assert_allclose(
                vals.T @ (w_quad * vals), bkd.eye(nterms), rtol=1e-8, atol=1e-10
            )

    def test_matches_legendre_for_uniform(self, bkd: Backend[Array]) -> None:
        """The canonical image of any uniform is the Legendre measure."""
        poly, _ = _canonical_polynomial(UniformMarginal(2.0, 7.0, bkd), bkd)
        poly.set_nterms(6)
        legendre = LegendrePolynomial1D(bkd)
        legendre.set_nterms(6)
        bkd.assert_allclose(
            poly.recursion_coefficients(),
            legendre.recursion_coefficients(),
            rtol=1e-8,
            atol=1e-10,
        )
        samples = bkd.reshape(bkd.linspace(-0.9, 0.9, 20), (1, -1))
        bkd.assert_allclose(poly(samples), legendre(samples), rtol=1e-8, atol=1e-10)

    def test_matches_jacobi_for_beta(self, bkd: Backend[Array]) -> None:
        """Beta(a, b) on [0, 1] maps to Jacobi(b - 1, a - 1) on [-1, 1]."""
        alpha, beta = 3.0, 2.0
        poly, _ = _canonical_polynomial(BetaMarginal(alpha, beta, bkd), bkd)
        poly.set_nterms(6)
        jacobi = JacobiPolynomial1D(beta - 1, alpha - 1, bkd)
        jacobi.set_nterms(6)
        bkd.assert_allclose(
            poly.recursion_coefficients(),
            jacobi.recursion_coefficients(),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_matches_jacobi_for_shifted_beta(self, bkd: Backend[Array]) -> None:
        """Beta on [0, 1] and on [2, 5] have the same canonical image."""
        alpha, beta = 2.0, 4.0
        poly_std, _ = _canonical_polynomial(BetaMarginal(alpha, beta, bkd), bkd)
        shifted = ScipyContinuousMarginal(
            stats.beta(alpha, beta, loc=2.0, scale=3.0), bkd
        )
        poly_shifted, _ = _canonical_polynomial(shifted, bkd)
        poly_std.set_nterms(5)
        poly_shifted.set_nterms(5)
        bkd.assert_allclose(
            poly_std.recursion_coefficients(),
            poly_shifted.recursion_coefficients(),
            rtol=1e-8,
            atol=1e-10,
        )

    def test_matches_hermite_for_gaussian(self, bkd: Backend[Array]) -> None:
        """N(0, 1) on its own domain gives probabilists' Hermite."""
        poly = ContinuousNumericOrthonormalPolynomial1D(
            GaussianMarginal(0.0, 1.0, bkd),
            bkd,
            integrator=UnboundedIntegrator(
                bkd, npoints=200, interval_size=0.5, atol=1e-15, rtol=1e-15
            ),
        )
        poly.set_nterms(4)
        hermite = HermitePolynomial1D(bkd, rho=0.0, prob_meas=True)
        hermite.set_nterms(4)
        numeric_ab = poly.recursion_coefficients()
        hermite_ab = hermite.recursion_coefficients()
        bkd.assert_allclose(numeric_ab[:, 0], hermite_ab[:, 0], rtol=0, atol=1e-5)
        bkd.assert_allclose(numeric_ab[:, 1], hermite_ab[:, 1], rtol=1e-6, atol=0)

    def test_matches_laguerre_for_gamma_unit_scale(self, bkd: Backend[Array]) -> None:
        """Gamma(shape, 1) on its own domain gives Laguerre(shape - 1)."""
        shape = 2.0
        poly = ContinuousNumericOrthonormalPolynomial1D(
            GammaMarginal(shape, 1.0, bkd=bkd),
            bkd,
            integrator=UnboundedIntegrator(
                bkd, npoints=200, interval_size=0.5, atol=1e-15, rtol=1e-15
            ),
        )
        poly.set_nterms(6)
        laguerre = LaguerrePolynomial1D(bkd, rho=shape - 1)
        laguerre.set_nterms(6)
        bkd.assert_allclose(
            poly.recursion_coefficients(),
            laguerre.recursion_coefficients(),
            rtol=1e-10,
            atol=1e-12,
        )

    def test_nterms_and_evaluation_shape(self, bkd: Backend[Array]) -> None:
        poly, _ = _canonical_polynomial(UniformMarginal(-1.0, 1.0, bkd), bkd)
        assert poly.nterms() == 0
        poly.set_nterms(5)
        assert poly.nterms() == 5
        assert poly(bkd.asarray([[-0.5, 0.0, 0.5]])).shape == (3, 5)

    def test_repr(self, bkd: Backend[Array]) -> None:
        poly, _ = _canonical_polynomial(BetaMarginal(2.0, 3.0, bkd), bkd)
        poly.set_nterms(5)
        repr_str = repr(poly)
        assert "ContinuousNumericOrthonormalPolynomial1D" in repr_str
        assert "BetaMarginal" in repr_str
        assert "nterms=5" in repr_str

    def test_first_polynomial_is_constant(self, bkd: Backend[Array]) -> None:
        """p_0 = 1 for any probability measure."""
        poly, _ = _canonical_polynomial(BetaMarginal(2.0, 3.0, bkd), bkd)
        poly.set_nterms(3)
        vals = poly(bkd.asarray([[-0.8, -0.2, 0.0, 0.4, 0.9]]))
        bkd.assert_allclose(vals[:, 0], bkd.ones((5,)), rtol=1e-12)

    def test_polynomials_are_normalized(self, bkd: Backend[Array]) -> None:
        """Jacobi(1, 2)'s Gauss rule integrates the products to delta_ij."""
        nterms = 6
        poly, _ = _canonical_polynomial(BetaMarginal(3.0, 2.0, bkd), bkd)
        poly.set_nterms(nterms)
        jacobi = JacobiPolynomial1D(1.0, 2.0, bkd)
        jacobi.set_nterms(nterms + 2)
        x_quad, w_quad = jacobi.gauss_quadrature_rule(nterms + 2)
        vals = poly(x_quad)
        bkd.assert_allclose(
            vals.T @ (w_quad * vals), bkd.eye(nterms), rtol=1e-8, atol=1e-10
        )


class TestAffineImageMeasure:
    def test_density_and_intervals_of_shifted_beta(self, bkd: Backend[Array]) -> None:
        """Beta(2, 3) on [2, 5] maps onto [-1, 1] with density scaled by 3/2."""
        marginal = ScipyContinuousMarginal(
            stats.beta(2.0, 3.0, loc=2.0, scale=3.0), bkd
        )
        image = AffineImageMeasure(marginal, BoundedAffineTransform1D(bkd, 2.0, 5.0))
        canonical = bkd.asarray([[-0.5, 0.0, 0.5]])
        user = bkd.asarray([[2.75, 3.5, 4.25]])
        bkd.assert_allclose(image.pdf(canonical), marginal.pdf(user) * 1.5, rtol=1e-14)
        bkd.assert_allclose(image.interval(1.0), bkd.asarray([[-1.0, 1.0]]), rtol=1e-14)
        assert image.is_bounded()

    def test_integrates_to_one(self, bkd: Backend[Array]) -> None:
        """The image of a probability measure is a probability measure."""
        marginal = GammaMarginal(3.0, 2.0, bkd=bkd)
        image = AffineImageMeasure(marginal, canonical_transform(marginal, bkd))
        support = image.interval(1.0)
        total = UnboundedIntegrator(bkd).integrate(
            lambda samples: image.pdf(samples)[0],
            bkd.to_float(support[0, 0]),
            bkd.to_float(support[0, 1]),
        )
        bkd.assert_allclose(bkd.asarray([total]), bkd.asarray([1.0]), rtol=1e-8)

    def test_rejects_non_transform(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="Univariate1DTransformProtocol"):
            AffineImageMeasure(
                BetaMarginal(2.0, 3.0, bkd),
                "not a transform",  # type: ignore[arg-type]
            )


class _PlainBeta23(Generic[Array]):
    """The Beta(2, 3) density 12 x (1 - x)^2 on [0, 1], not a marginal."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def pdf(self, samples: Array) -> Array:
        return 12.0 * samples * (1.0 - samples) ** 2

    def is_bounded(self) -> bool:
        return True

    def interval(self, alpha: float) -> Array:
        return self._bkd.asarray([[0.0, 1.0]])


class _PlainStandardNormal(Generic[Array]):
    """The standard normal density on the whole line, not a marginal."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def pdf(self, samples: Array) -> Array:
        return self._bkd.exp(-0.5 * samples**2) / math.sqrt(2.0 * math.pi)

    def is_bounded(self) -> bool:
        return False

    def interval(self, alpha: float) -> Array:
        return self._bkd.asarray([[-math.inf, math.inf]])


class TestPlainMeasure:
    """Any object with pdf, is_bounded and interval is a measure here."""

    def test_plain_beta_gives_jacobi(self, bkd: Backend[Array]) -> None:
        """Beta(2, 3) mapped onto [-1, 1] is Jacobi(beta-1, alpha-1) = (2, 1)."""
        measure = AffineImageMeasure(
            _PlainBeta23(bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
        )
        poly = ContinuousNumericOrthonormalPolynomial1D(measure, bkd)
        jacobi = JacobiPolynomial1D(2.0, 1.0, bkd)
        bkd.assert_allclose(
            poly._get_recursion_coefficients(6),
            jacobi._get_recursion_coefficients(6),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_plain_normal_gives_hermite(self, bkd: Backend[Array]) -> None:
        """Probabilists' Hermite: a_n = 0, b_n = sqrt(n)."""
        poly = ContinuousNumericOrthonormalPolynomial1D(
            _PlainStandardNormal(bkd),
            bkd,
            integrator=UnboundedIntegrator(
                bkd, npoints=200, interval_size=0.5, atol=1e-15, rtol=1e-15
            ),
        )
        ab = poly._get_recursion_coefficients(4)
        bkd.assert_allclose(ab[:, 0], bkd.zeros((4,)), atol=1e-5)
        bkd.assert_allclose(
            ab[:, 1], bkd.asarray([1.0, 1.0, math.sqrt(2.0), math.sqrt(3.0)]), rtol=1e-6
        )

    def test_rejects_object_without_interval(self, bkd: Backend[Array]) -> None:
        class _NoInterval:
            def pdf(self, samples: Array) -> Array:
                return samples

            def is_bounded(self) -> bool:
                return True

        with pytest.raises(TypeError, match="ContinuousMeasureProtocol"):
            ContinuousNumericOrthonormalPolynomial1D(
                _NoInterval(),  # type: ignore[arg-type]
                bkd,
            )
