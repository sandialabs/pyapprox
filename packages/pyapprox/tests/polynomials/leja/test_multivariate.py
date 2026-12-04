"""Tests for multivariate Leja and Fekete sampling."""

from typing import Generic

from pyapprox.polynomials.leja.protocols import LejaWeightingProtocol
from pyapprox.util.backends.protocols import Array, Backend


class _AllButNewest(Generic[Array]):
    """A weighting evaluated on all but the newest basis function."""

    def __init__(self, weighting: LejaWeightingProtocol[Array]) -> None:
        self._weighting = weighting

    def bkd(self) -> Backend[Array]:
        return self._weighting.bkd()

    def __call__(self, samples: Array, basis_values: Array) -> Array:
        return self._weighting(samples, basis_values[:, :-1])

    def jacobian(
        self, samples: Array, basis_values: Array, basis_jacobians: Array
    ) -> Array:
        return self._weighting.jacobian(
            samples, basis_values[:, :-1], basis_jacobians[:, :-1]
        )


class TestFeketeSampler:
    """Tests for Fekete point sampling."""

    def test_fekete_sample_count(self, bkd: Backend[Array]) -> None:
        """Test that Fekete sampler returns correct number of points."""
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.polynomials.leja import FeketeSampler
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        # Create a simple 1D basis
        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(5)

        # Create multivariate basis wrapper
        idx_gen = HyperbolicIndexGenerator(1, 4, 1.0, bkd)
        basis = MultiIndexBasis([poly], bkd, idx_gen.get_indices())

        # Generate candidates
        candidates = bkd.linspace(-1, 1, 20)[None, :]

        sampler = FeketeSampler(bkd, basis, candidates)
        selected = sampler.sample(5)

        assert selected.shape == (1, 5)

    def test_fekete_selected_indices(self, bkd: Backend[Array]) -> None:
        """Test that selected indices are valid."""
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.polynomials.leja import FeketeSampler
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(5)

        idx_gen = HyperbolicIndexGenerator(1, 4, 1.0, bkd)
        basis = MultiIndexBasis([poly], bkd, idx_gen.get_indices())

        candidates = bkd.linspace(-1, 1, 20)[None, :]
        ncandidates = candidates.shape[1]

        sampler = FeketeSampler(bkd, basis, candidates)
        sampler.sample(5)

        indices = sampler.get_selected_indices()
        assert len(indices) == 5
        for idx in indices:
            assert 0 <= int(idx) < ncandidates


class TestLejaSampler:
    """Tests for multivariate Leja sampling."""

    def test_leja_sample_count(self, bkd: Backend[Array]) -> None:
        """Test that Leja sampler returns correct number of points."""
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.polynomials.leja import LejaSampler
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        # Create a simple 1D basis
        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(5)

        # Create multivariate basis wrapper
        idx_gen = HyperbolicIndexGenerator(1, 4, 1.0, bkd)
        basis = MultiIndexBasis([poly], bkd, idx_gen.get_indices())

        # Generate candidates
        candidates = bkd.linspace(-1, 1, 20)[None, :]

        sampler = LejaSampler(bkd, basis, candidates)
        selected = sampler.sample(5)

        assert selected.shape == (1, 5)

    def test_leja_incremental(self, bkd: Backend[Array]) -> None:
        """Test incremental Leja sampling."""
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.polynomials.leja import LejaSampler
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(5)

        idx_gen = HyperbolicIndexGenerator(1, 4, 1.0, bkd)
        basis = MultiIndexBasis([poly], bkd, idx_gen.get_indices())

        candidates = bkd.linspace(-1, 1, 20)[None, :]

        sampler = LejaSampler(bkd, basis, candidates)

        # Sample 3 points
        sampler.sample(3)
        assert sampler.nsamples() == 3

        # Add 2 more incrementally
        new_samples = sampler.sample_incremental(2)
        assert new_samples.shape == (1, 2)
        assert sampler.nsamples() == 5

    def test_leja_selected_indices(self, bkd: Backend[Array]) -> None:
        """Test that selected indices are valid and consistent."""
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.polynomials.leja import LejaSampler
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(5)

        idx_gen = HyperbolicIndexGenerator(1, 4, 1.0, bkd)
        basis = MultiIndexBasis([poly], bkd, idx_gen.get_indices())

        candidates = bkd.linspace(-1, 1, 20)[None, :]
        ncandidates = candidates.shape[1]

        sampler = LejaSampler(bkd, basis, candidates)
        sampler.sample(5)

        indices = sampler.get_selected_indices()
        assert len(indices) == 5
        for idx in indices:
            assert 0 <= int(idx) < ncandidates

    def test_1d_multivariate_matches_univariate_with_optimal_candidates(
        self,
        bkd: Backend[Array],
    ) -> None:
        """1D multivariate Leja recovers the univariate weighted Leja sequence
        when the candidates contain its points.

        The univariate sequence chooses point ``k + 1`` with Christoffel
        weights of the first ``k`` basis functions, so its weights change
        every step. The multivariate sampler matches it by growing the
        basis one function per step (``extend_basis``), weighting with all
        but the newest function. The optimal points are placed after the
        other candidates so that recovering them cannot come from the
        candidate order. The extra candidates exclude the endpoints: the
        bounded optimizer stops just inside them (about 1e-4 away) where the
        weighted residual is largest at the endpoint itself, so an endpoint
        candidate would rightly be preferred.
        """
        from pyapprox.multiindex import (
            HyperbolicIndexGenerator,
        )
        from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
        from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
            ScipyTrustConstr,
        )
        from pyapprox.polynomials.leja import (
            ChristoffelWeighting,
            LejaSampler,
            LejaSequence1D,
        )
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.surrogates.affine.basis import MultiIndexBasis

        npts = 5

        poly = LegendrePolynomial1D(bkd)
        weighting = ChristoffelWeighting(bkd)
        univariate_leja = LejaSequence1D(
            bkd, poly, weighting, (-1.0, 1.0), ScipyTrustConstr(BackendCoordinates(bkd))
        )
        optimal_samples, _ = univariate_leja.quadrature_rule(npts)

        extra_candidates = bkd.linspace(-1, 1, 52)[None, 1:-1]
        candidates = bkd.hstack([extra_candidates, optimal_samples])
        first = extra_candidates.shape[1]

        def basis_of_size(nterms: int) -> MultiIndexBasis[Array]:
            poly_mv = LegendrePolynomial1D(bkd)
            poly_mv.set_nterms(nterms)
            indices = HyperbolicIndexGenerator(1, nterms - 1, 1.0, bkd).get_indices()
            return MultiIndexBasis([poly_mv], bkd, indices)

        sampler = LejaSampler(
            bkd,
            basis_of_size(2),
            candidates,
            weighting=_AllButNewest(weighting),
        )
        sampler.set_initial_pivots(bkd.asarray([first], dtype=bkd.index_dtype()))
        sampler.sample(1)
        for nselected in range(2, npts + 1):
            sampler.sample(nselected)
            if nselected < npts:
                sampler.extend_basis(basis_of_size(nselected + 1))

        bkd.assert_allclose(
            sampler.get_selected_indices(),
            bkd.arange(first, first + npts, dtype=bkd.index_dtype()),
        )
