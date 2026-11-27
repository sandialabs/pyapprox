"""Tests for a KLE estimated from field samples.

The snapshot fit is tested in ``tests/linalg/lowrank/test_pod.py``.
What is tested here is the expansion read from it: the covariance
scaling of the eigenvalues, the field it evaluates, and that the
estimated spectrum converges to the operator it was sampled from.
"""

import numpy as np
import pytest

from pyapprox.kernels.matern import ExponentialKernel
from pyapprox.linalg.inner_product import DiagonalInnerProduct
from pyapprox.polynomials.univariate.globalpoly import (
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    GaussQuadratureRule,
)
from pyapprox.randomfields.empirical_kle import empirical_kle
from pyapprox.randomfields.mesh_kle import MeshKLE
from pyapprox.randomfields.precomputed_kle import PrecomputedKLE
from pyapprox.randomfields.protocols import KLEProtocol
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.markers import slow_test


def _gauss_legendre_quad(
    lb: float, ub: float, npts: int, bkd: Backend[Array]
) -> tuple[Array, Array]:
    """Gauss-Legendre quadrature on [lb, ub] for Lebesgue integration."""
    poly = LegendrePolynomial1D(bkd)
    poly.set_nterms(npts)
    quad_rule = GaussQuadratureRule(poly)
    pts, wts = quad_rule(npts)
    dom_len = ub - lb
    pts = pts * (dom_len / 2.0) + (lb + ub) / 2.0
    wts = wts * dom_len
    return pts, wts[:, 0]


def _low_rank_snapshots(
    bkd: Backend[Array], ncoords: int = 30, nsamples: int = 20
) -> Array:
    rng = np.random.RandomState(0)
    return bkd.asarray(rng.normal(size=(ncoords, 8)) @ rng.normal(size=(8, nsamples)))


class TestRecordedValues:
    """Pinned outputs for fixed inputs, so the estimate cannot drift.

    Recorded from the snapshot KLE class this function replaces, on
    ``RandomState(0).standard_normal((5, 4))``, centered and in the
    diagonal metric ``linspace(0.5, 2.0, 5)``. ``field_at_ones`` is the
    expansion evaluated at a coefficient vector of ones.
    """

    _EIGENVALUES = [3.5536422062162725, 0.7325393755749108, 0.08219884922126482]
    _WEIGHTED = [
        [0.06766619928569866, 0.7956180401974593, -0.17544346588679374],
        [1.143680391900934, 0.4559440162471772, 0.18935217895658984],
        [-0.5686663761781077, 0.37414206647118875, -0.07504229846491475],
        [0.2383478687279265, 0.11869095554063505, -0.013377099602293064],
        [0.9773193011078849, -0.13465864303424846, -0.1185457842047214],
    ]
    _MEAN = [
        1.3459601844105211,
        0.422252829875362,
        0.47642418206716686,
        0.41506257543987857,
        0.18697319293524545,
    ]
    _FIELD_AT_ONES = [
        2.033800958006885,
        2.211229416980063,
        0.2068575738953332,
        0.758724300106147,
        0.9110880668041605,
    ]

    def test_reproduces_the_recorded_expansion(self, bkd: Backend[Array]) -> None:
        data = bkd.asarray(np.random.RandomState(0).standard_normal((5, 4)))
        weights = bkd.asarray(np.linspace(0.5, 2.0, 5))
        kle = empirical_kle(data, bkd, metric=DiagonalInnerProduct(weights, bkd))
        bkd.assert_allclose(
            kle.eigenvalues(), bkd.asarray(self._EIGENVALUES), rtol=1e-12
        )
        bkd.assert_allclose(
            kle.weighted_eigenvectors(),
            bkd.asarray(self._WEIGHTED),
            rtol=1e-12,
            atol=1e-12,
        )
        bkd.assert_allclose(kle.mean_field(), bkd.asarray(self._MEAN), rtol=1e-12)
        bkd.assert_allclose(
            kle(bkd.ones((3, 1)))[:, 0],
            bkd.asarray(self._FIELD_AT_ONES),
            rtol=1e-12,
        )


class TestTheExpansion:
    def test_is_a_kle(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_low_rank_snapshots(bkd), bkd, nterms=4)
        assert isinstance(kle, PrecomputedKLE)
        assert isinstance(kle, KLEProtocol)

    def test_weighted_is_the_unweighted_basis_scaled(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_low_rank_snapshots(bkd), bkd, nterms=4)
        bkd.assert_allclose(
            kle.weighted_eigenvectors(),
            kle.eigenvectors() * bkd.sqrt(kle.eigenvalues()),
            atol=1e-14,
        )

    def test_a_single_mode_evaluates(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_low_rank_snapshots(bkd), bkd, nterms=1)
        assert kle(bkd.ones((1, 3))).shape == (30, 3)

    def test_call_matches_the_weighted_basis(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_low_rank_snapshots(bkd), bkd, nterms=4)
        coef = bkd.asarray(np.random.RandomState(1).normal(size=(4, 7)))
        expected = kle.mean_field()[:, None] + kle.weighted_eigenvectors() @ coef
        bkd.assert_allclose(kle(coef), expected, atol=1e-13)

    def test_eigenvalues_are_the_sample_covariance(self, bkd: Backend[Array]) -> None:
        """Bessel-corrected: the eigenvalues of A A^T / (n - 1)."""
        data = _low_rank_snapshots(bkd)
        kle = empirical_kle(data, bkd)
        centered = data - bkd.mean(data, axis=1)[:, None]
        covariance = centered @ centered.T / (int(data.shape[1]) - 1)
        nterms = kle.nterms()
        bkd.assert_allclose(
            bkd.flip(bkd.eigh(covariance)[0])[:nterms],
            kle.eigenvalues(),
            rtol=1e-10,
        )

    def test_centered_realizations_are_about_the_mean(
        self, bkd: Backend[Array]
    ) -> None:
        data = _low_rank_snapshots(bkd)
        kle = empirical_kle(data, bkd, nterms=3)
        bkd.assert_allclose(
            kle(bkd.zeros((3, 1)))[:, 0], bkd.mean(data, axis=1), rtol=1e-12
        )

    def test_uncentered_has_a_zero_mean(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_low_rank_snapshots(bkd), bkd, nterms=3, center=False)
        bkd.assert_allclose(kle.mean_field(), bkd.zeros((30,)), atol=0.0)

    def test_sigma_and_use_log_reach_the_expansion(self, bkd: Backend[Array]) -> None:
        data = _low_rank_snapshots(bkd)
        plain = empirical_kle(data, bkd, nterms=3)
        scaled = empirical_kle(data, bkd, nterms=3, sigma=2.0, use_log=True)
        coef = bkd.ones((3, 2))
        expected = bkd.exp(
            plain.mean_field()[:, None] + 2.0 * plain.weighted_eigenvectors() @ coef
        )
        bkd.assert_allclose(scaled(coef), expected, rtol=1e-12)
        assert scaled.use_log()

    def test_rejects_nterms_with_variance_fraction(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="not both"):
            empirical_kle(
                _low_rank_snapshots(bkd), bkd, nterms=3, variance_fraction=0.9
            )


class TestAgainstAKernelKLE:
    """Realizations of a MeshKLE give back its spectrum."""

    def _mesh_kle(
        self, bkd: Backend[Array], weighted: bool
    ) -> tuple[MeshKLE[Array], Array]:
        mesh_coords, weights = _gauss_legendre_quad(0.0, 2.0, 2**6 + 1, bkd)
        kernel = ExponentialKernel(bkd.asarray([1.0]), (0.01, 100.0), 1, bkd)
        kle = MeshKLE(
            mesh_coords,
            kernel,
            sigma=1.0,
            nterms=3,
            quad_weights=weights if weighted else None,
            bkd=bkd,
        )
        return kle, weights

    def test_eigenvalues_match_without_weights(self, bkd: Backend[Array]) -> None:
        kle, _ = self._mesh_kle(bkd, False)
        coef = bkd.asarray(np.random.normal(0.0, 1.0, (3, 10000)))
        estimated = empirical_kle(kle(coef), bkd, nterms=3, center=False)
        bkd.assert_allclose(
            bkd.sqrt(estimated.eigenvalues()),
            bkd.sqrt(kle.eigenvalues()),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_eigenvalues_match_with_weights(self, bkd: Backend[Array]) -> None:
        kle, weights = self._mesh_kle(bkd, True)
        coef = bkd.asarray(np.random.normal(0.0, 1.0, (3, 10000)))
        estimated = empirical_kle(
            kle(coef),
            bkd,
            nterms=3,
            center=False,
            metric=DiagonalInnerProduct(weights, bkd),
        )
        bkd.assert_allclose(
            bkd.sqrt(estimated.eigenvalues()),
            bkd.sqrt(kle.eigenvalues()),
            atol=1e-2,
            rtol=1e-2,
        )


class TestSampleConvergence:
    """The estimated spectrum must converge to the operator's own."""

    @slow_test
    def test_eigenvalues_converge_at_monte_carlo_rate(
        self, bkd: Backend[Array]
    ) -> None:
        r"""Error falls as :math:`n^{-1/2}`, the Monte Carlo rate.

        The seeds are fixed, so the fitted rate is deterministic.
        Averaging over 128 repeats per sample count is what makes it
        stable -- at 16 repeats the same measurement gives -0.23. Do not
        reduce the repeat count without re-measuring; the band below has
        about 0.02 of margin on each side.
        """
        nterms, npts, nrepeats = 3, 17, 128
        counts = (500, 2000, 8000)

        coords = bkd.asarray(np.linspace(0.0, 2.0, npts)[None, :])
        kernel = ExponentialKernel(bkd.asarray([1.0]), (0.01, 100.0), 1, bkd)
        exact = MeshKLE(
            coords, kernel, sigma=1.0, nterms=nterms, quad_weights=None, bkd=bkd
        )
        truth = exact.eigenvalues()
        scale = bkd.to_float(bkd.max(bkd.abs(truth)))

        errors = []
        for nsamples in counts:
            total = 0.0
            for seed in range(nrepeats):
                rng = np.random.RandomState(seed)
                coef = bkd.asarray(rng.normal(0.0, 1.0, (nterms, nsamples)))
                estimated = empirical_kle(
                    exact(coef), bkd, nterms=nterms, center=False
                ).eigenvalues()
                total += bkd.to_float(bkd.max(bkd.abs(estimated - truth))) / scale
            errors.append(total / nrepeats)

        rate = float(np.polyfit(np.log(counts), np.log(errors), 1)[0])
        assert -0.52 < rate < -0.48, f"rate {rate} is not ~-0.5: {errors}"
