"""Tests for basis factory system.

Tests run on both NumPy and PyTorch backends using the base class pattern.
"""

from typing import Any, Optional, Tuple, Type

import pytest
from numpy.typing import NDArray
from scipy import stats

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.result import OptimizerResult
from pyapprox.optimization.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.scipy.scipy_trust_constr import ScipyTrustConstr
from pyapprox.polynomials.leja.protocols import LejaWeightingProtocol
from pyapprox.polynomials.leja.univariate import (
    LejaObjective,
    LejaSequence1D,
    TwoPointLejaObjective,
)
from pyapprox.polynomials.leja.weighting import (
    ChristoffelWeighting,
    CompositeWeighting,
)
from pyapprox.polynomials.univariate import LegendrePolynomial1D
from pyapprox.polynomials.univariate.lagrange import LagrangeBasis1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate import (
    BetaMarginal,
    GaussianMarginal,
    UniformMarginal,
)
from pyapprox.probability.univariate.scipy_discrete import ScipyDiscreteMarginal
from pyapprox.surrogates.affine.marginal_bases import (
    DefaultPairing,
    MarginalPolynomial,
    exact_polynomial_for_marginal,
    transform_for_marginal,
)
from pyapprox.surrogates.sparsegrids.basis_factory import (
    BasisFactoryProtocol,
    ClenshawCurtisLagrangeFactory,
    GaussLagrangeFactory,
    LejaLagrangeFactory,
    PrebuiltBasisFactory,
    canonical_leja_sequence,
    get_bounds_from_marginal,
)
from pyapprox.util.backends.numpy import NumpyBkd
from pyapprox.util.backends.protocols import Array, Backend

_NpArray = NDArray[Any]


class _CountingOptimizer:
    """Trust-constr that counts its runs."""

    def __init__(self, inner: ScipyTrustConstr[_NpArray]) -> None:
        self._inner = inner
        self.nruns = 0

    def minimize(
        self, formulation: Formulation[_NpArray, _NpArray], start: Iterate[_NpArray]
    ) -> OptimizerResult[_NpArray, _NpArray]:
        self.nruns += 1
        return self._inner.minimize(formulation, start)


# =============================================================================
# GaussLagrangeFactory tests
# =============================================================================


class TestGaussLagrangeFactory:
    """Tests for GaussLagrangeFactory."""

    def test_uniform_marginal_quadrature_in_user_domain(
        self, bkd: Backend[Array]
    ) -> None:
        """Test that Uniform[0,1] returns quadrature points in [0,1]."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)
        samples, weights = basis.quadrature_rule()

        # Samples should be in [0, 1], not [-1, 1]
        min_val = float(bkd.min(samples))
        max_val = float(bkd.max(samples))

        assert min_val >= 0.0
        assert max_val <= 1.0

        # For Gauss-Legendre on [0,1] with 5 points, samples should NOT
        # include exactly 0 or 1 (those are boundary points)
        assert min_val > 0.0
        assert max_val < 1.0

    def test_uniform_marginal_integration_exact(self, bkd: Backend[Array]) -> None:
        """Test that integration of x over [0,1] gives mean=0.5."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = x over [0, 1] with uniform density
        # Expected mean = 0.5
        x = samples[0, :]
        mean = float(bkd.sum(x * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([mean]),
            bkd.asarray([0.5]),
            rtol=1e-12,
        )

    def test_uniform_marginal_variance_exact(self, bkd: Backend[Array]) -> None:
        """Test that integration of (x-0.5)^2 over [0,1] gives variance=1/12."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = (x - 0.5)^2 over [0, 1] with uniform density
        # Expected variance = 1/12
        x = samples[0, :]
        variance = float(bkd.sum((x - 0.5) ** 2 * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([variance]),
            bkd.asarray([1.0 / 12.0]),
            rtol=1e-12,
        )

    def test_gaussian_marginal_quadrature_in_user_domain(
        self, bkd: Backend[Array]
    ) -> None:
        """Test that N(5, 2^2) returns quadrature points centered at 5."""
        marginal = GaussianMarginal(mean=5.0, stdev=2.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)
        samples, weights = basis.quadrature_rule()

        # Samples should be centered around mean=5
        sample_mean = float(bkd.mean(samples))
        assert sample_mean > 3.0  # Not centered at 0
        assert sample_mean < 7.0

    def test_gaussian_marginal_integration_mean(self, bkd: Backend[Array]) -> None:
        """Test that integration of x gives mean=5 for N(5, 2^2)."""
        marginal = GaussianMarginal(mean=5.0, stdev=2.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(10)  # More points for Hermite quadrature
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = x
        # Expected mean = 5
        x = samples[0, :]
        mean = float(bkd.sum(x * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([mean]),
            bkd.asarray([5.0]),
            rtol=1e-10,
        )

    def test_gaussian_marginal_integration_variance(self, bkd: Backend[Array]) -> None:
        """Test that integration of (x-5)^2 gives variance=4 for N(5, 2^2)."""
        marginal = GaussianMarginal(mean=5.0, stdev=2.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(10)
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = (x - 5)^2
        # Expected variance = 4
        x = samples[0, :]
        variance = float(bkd.sum((x - 5.0) ** 2 * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([variance]),
            bkd.asarray([4.0]),
            rtol=1e-10,
        )

    def test_beta_marginal_quadrature_in_user_domain(self, bkd: Backend[Array]) -> None:
        """Test that Beta(2, 5) returns quadrature points in [0, 1]."""
        marginal = BetaMarginal(alpha=2.0, beta=5.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)
        samples, weights = basis.quadrature_rule()

        # Samples should be in [0, 1]
        min_val = float(bkd.min(samples))
        max_val = float(bkd.max(samples))

        assert min_val >= 0.0
        assert max_val <= 1.0

    def test_beta_marginal_integration_mean(self, bkd: Backend[Array]) -> None:
        """Test that integration of x gives correct mean for Beta(2, 5)."""
        alpha, beta = 2.0, 5.0
        marginal = BetaMarginal(alpha=alpha, beta=beta, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(10)
        samples, weights = basis.quadrature_rule()

        # Expected mean = alpha / (alpha + beta) = 2/7
        expected_mean = alpha / (alpha + beta)
        x = samples[0, :]
        computed_mean = float(bkd.sum(x * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([computed_mean]),
            bkd.asarray([expected_mean]),
            rtol=1e-10,
        )

    def test_factory_creates_independent_bases(self, bkd: Backend[Array]) -> None:
        """Test that each create_basis() call returns independent bases."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        basis1 = factory.create_basis()
        basis2 = factory.create_basis()

        # Set different nterms
        basis1.set_nterms(3)
        basis2.set_nterms(7)

        # They should have different numbers of samples
        samples1, _ = basis1.quadrature_rule()
        samples2, _ = basis2.quadrature_rule()

        assert samples1.shape[1] == 3
        assert samples2.shape[1] == 7

    def test_factory_implements_protocol(self, bkd: Backend[Array]) -> None:
        """Test that factory implements BasisFactoryProtocol."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = GaussLagrangeFactory(marginal, bkd)

        assert isinstance(factory, BasisFactoryProtocol)


# =============================================================================
# PrebuiltBasisFactory tests
# =============================================================================


class TestPrebuiltBasisFactory:
    """Tests for PrebuiltBasisFactory."""

    def test_wraps_existing_basis(self, bkd: Backend[Array]) -> None:
        """Test that PrebuiltBasisFactory creates LagrangeBasis1D from basis quadrature.

        PrebuiltBasisFactory extracts the quadrature rule from the wrapped basis
        and creates fresh LagrangeBasis1D instances each time. This ensures
        independent state for each subspace in a sparse grid.
        """
        basis = LegendrePolynomial1D(bkd)
        factory = PrebuiltBasisFactory(basis)

        # create_basis() returns LagrangeBasis1D, not the original basis
        created = factory.create_basis()
        assert isinstance(created, LagrangeBasis1D)

        # Each call creates an independent instance
        created2 = factory.create_basis()
        assert created is not created2

        # The bases should have independent state
        created.set_nterms(3)
        created2.set_nterms(5)
        assert created.nterms() == 3
        assert created2.nterms() == 5

    def test_factory_implements_protocol(self, bkd: Backend[Array]) -> None:
        """Test that factory implements BasisFactoryProtocol."""
        basis = LegendrePolynomial1D(bkd)
        factory = PrebuiltBasisFactory(basis)

        assert isinstance(factory, BasisFactoryProtocol)

    def test_returns_same_backend(self, bkd: Backend[Array]) -> None:
        """Test that factory returns same backend as wrapped basis."""
        basis = LegendrePolynomial1D(bkd)
        factory = PrebuiltBasisFactory(basis)

        assert factory.bkd() is basis.bkd()


# =============================================================================
# Helper function tests
# =============================================================================


class TestHelperFunctions:
    """Tests for helper functions."""

    def test_get_bounds_uniform(self, bkd: Backend[Array]) -> None:
        """Test get_bounds_from_marginal for UniformMarginal."""
        marginal = UniformMarginal(lower=2.0, upper=5.0, bkd=bkd)
        lb, ub = get_bounds_from_marginal(marginal)

        assert lb == 2.0
        assert ub == 5.0

    def test_get_bounds_gaussian(self, bkd: Backend[Array]) -> None:
        """Test get_bounds_from_marginal for GaussianMarginal."""
        marginal = GaussianMarginal(mean=0.0, stdev=1.0, bkd=bkd)
        lb, ub = get_bounds_from_marginal(marginal, eps=1e-6)

        # For standard normal, eps=1e-6 gives approximately [-4.75, 4.75]
        assert lb < -4.0
        assert ub > 4.0

    def test_get_transform_uniform(self, bkd: Backend[Array]) -> None:
        """Test transform_for_marginal for UniformMarginal."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        transform = transform_for_marginal(marginal, bkd)

        # Map canonical [-1, 1] to user [0, 1]
        canonical = bkd.asarray([[-1.0, 0.0, 1.0]])
        user = transform.map_from_canonical(canonical)

        expected = bkd.asarray([[0.0, 0.5, 1.0]])
        bkd.assert_allclose(user, expected, rtol=1e-12)

    def test_get_transform_gaussian(self, bkd: Backend[Array]) -> None:
        """Test transform_for_marginal for GaussianMarginal."""
        marginal = GaussianMarginal(mean=5.0, stdev=2.0, bkd=bkd)
        transform = transform_for_marginal(marginal, bkd)

        # Map canonical N(0,1) points to user N(5, 4)
        # z = -1, 0, 1 -> x = 5 + 2*z = 3, 5, 7
        canonical = bkd.asarray([[-1.0, 0.0, 1.0]])
        user = transform.map_from_canonical(canonical)

        expected = bkd.asarray([[3.0, 5.0, 7.0]])
        bkd.assert_allclose(user, expected, rtol=1e-12)


# =============================================================================
# Explicit Leja sequence sharing tests
# =============================================================================


class _CountingObjective(LejaObjective[Any]):
    """One-point Leja objective that counts the steps it serves.

    Each step of a Leja sequence asks its objective for initial
    iterates once, so the count is the number of points placed by
    optimization, summed over every sequence using this class.
    """

    nsteps = 0

    def initial_iterates_and_bounds(self) -> Tuple[Any, list[Any]]:
        type(self).nsteps += 1
        return super().initial_iterates_and_bounds()


def _leja_rule(
    factory: LejaLagrangeFactory[Array], npoints: int
) -> Tuple[Array, Array]:
    basis = factory.create_basis()
    basis.set_nterms(npoints)
    return basis.quadrature_rule()


class TestExplicitLejaSharing:
    """Factories share a canonical sequence only when given the same one."""

    @pytest.mark.parametrize(
        "make_marginals",
        [
            pytest.param(
                lambda bkd: (
                    UniformMarginal(0.0, 1.0, bkd),
                    UniformMarginal(-5.0, 3.0, bkd),
                ),
                id="uniform",
            ),
            pytest.param(
                lambda bkd: (
                    GaussianMarginal(0.0, 1.0, bkd),
                    GaussianMarginal(2.0, 3.0, bkd),
                ),
                id="gaussian",
            ),
        ],
    )
    def test_affinely_related_marginals_share_one_sequence(
        self, bkd: Backend[Array], make_marginals: Any
    ) -> None:
        """The search runs once; each factory maps the shared points."""
        first, second = make_marginals(bkd)
        _CountingObjective.nsteps = 0
        sequence = canonical_leja_sequence(
            first, bkd, objective_class=_CountingObjective
        )
        factories = [
            LejaLagrangeFactory(m, bkd, sequence=sequence) for m in (first, second)
        ]
        npoints = 6
        rules = [_leja_rule(f, npoints) for f in factories]

        # One step per point after the seed, for both factories together.
        assert _CountingObjective.nsteps == npoints - 1

        # Each factory's points are the shared canonical points mapped
        # through its own transform, and the weights are shared.
        canonical = transform_for_marginal(first, bkd).map_to_canonical(rules[0][0])
        for marginal, (points, weights) in zip((first, second), rules):
            transform = transform_for_marginal(marginal, bkd)
            bkd.assert_allclose(
                points, transform.map_from_canonical(canonical), rtol=1e-12
            )
            bkd.assert_allclose(weights, rules[0][1], rtol=1e-12)

    def test_factories_without_a_sequence_do_not_share(
        self, numpy_bkd: NumpyBkd
    ) -> None:
        """Two factories for one marginal each run their own search."""
        marginal = UniformMarginal(0.0, 1.0, numpy_bkd)
        _CountingObjective.nsteps = 0
        rules = [
            _leja_rule(
                LejaLagrangeFactory(
                    marginal, numpy_bkd, objective_class=_CountingObjective
                ),
                5,
            )
            for _ in range(2)
        ]
        assert _CountingObjective.nsteps == 2 * 4
        numpy_bkd.assert_allclose(rules[0][0], rules[1][0], rtol=1e-12)

    def test_shared_sequence_matches_a_private_one(self, numpy_bkd: NumpyBkd) -> None:
        """Sharing changes how often the sequence is computed, not its points."""
        reference = UniformMarginal(0.0, 1.0, numpy_bkd)
        target = UniformMarginal(-5.0, 3.0, numpy_bkd)
        # Extend the shared sequence from the reference domain, then read
        # the target domain from it.
        sequence = canonical_leja_sequence(reference, numpy_bkd)
        _leja_rule(LejaLagrangeFactory(reference, numpy_bkd, sequence=sequence), 6)
        shared = _leja_rule(
            LejaLagrangeFactory(target, numpy_bkd, sequence=sequence), 6
        )
        private = _leja_rule(LejaLagrangeFactory(target, numpy_bkd), 6)
        numpy_bkd.assert_allclose(shared[0], private[0], rtol=1e-12)
        numpy_bkd.assert_allclose(shared[1], private[1], rtol=1e-12)

    @pytest.mark.parametrize(
        "name", ["weighting", "eps", "objective_class", "optimizer"]
    )
    def test_sequence_rejects_a_configuration_of_its_own(
        self, numpy_bkd: NumpyBkd, name: str
    ) -> None:
        """The sequence already fixes these, so passing one is a conflict."""
        marginal = UniformMarginal(0.0, 1.0, numpy_bkd)
        values = {
            "weighting": ChristoffelWeighting(numpy_bkd),
            "eps": 1e-6,
            "objective_class": LejaObjective,
            "optimizer": ScipyTrustConstr(BackendCoordinates(numpy_bkd)),
        }
        sequence = canonical_leja_sequence(marginal, numpy_bkd)
        with pytest.raises(ValueError, match=f"{name} cannot be passed"):
            LejaLagrangeFactory(
                marginal,
                numpy_bkd,
                sequence=sequence,
                **{name: values[name]},  # type: ignore[arg-type]
            )

    def test_rejects_a_sequence_that_is_not_one(self, numpy_bkd: NumpyBkd) -> None:
        """Checked at construction."""
        marginal = UniformMarginal(0.0, 1.0, numpy_bkd)
        with pytest.raises(TypeError, match="LejaSequence1DProtocol"):
            LejaLagrangeFactory(
                marginal,
                numpy_bkd,
                sequence=object(),  # type: ignore[arg-type]
            )

    def test_composite_weighting_and_injected_optimizer_reach_the_sequence(
        self, numpy_bkd: NumpyBkd
    ) -> None:
        """canonical_leja_sequence passes its configuration through."""
        marginal = UniformMarginal(0.0, 1.0, numpy_bkd)
        counting = _CountingOptimizer(ScipyTrustConstr(BackendCoordinates(numpy_bkd)))
        sequence = canonical_leja_sequence(
            marginal,
            numpy_bkd,
            weighting=CompositeWeighting(numpy_bkd, ChristoffelWeighting(numpy_bkd)),
            optimizer=counting,
        )
        points = _leja_rule(
            LejaLagrangeFactory(marginal, numpy_bkd, sequence=sequence), 4
        )[0]
        assert counting.nruns > 0
        assert float(numpy_bkd.min(points)) >= 0.0
        assert float(numpy_bkd.max(points)) <= 1.0


# =============================================================================
# LejaLagrangeFactory tests (basic - Leja is expensive)
# =============================================================================


class TestLejaLagrangeFactory:
    """Basic tests for LejaLagrangeFactory."""

    def test_factory_implements_protocol(self, bkd: Backend[Array]) -> None:
        """Test that factory implements BasisFactoryProtocol."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = LejaLagrangeFactory(marginal, bkd)

        assert isinstance(factory, BasisFactoryProtocol)

    def test_uniform_marginal_basic(self, bkd: Backend[Array]) -> None:
        """Test basic Leja factory creation for Uniform marginal."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = LejaLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(3)  # Small number for speed
        samples, weights = basis.quadrature_rule()

        # Samples should be in [0, 1]
        min_val = float(bkd.min(samples))
        max_val = float(bkd.max(samples))

        assert min_val >= 0.0
        assert max_val <= 1.0

    def test_leja_caching(self, bkd: Backend[Array]) -> None:
        """Test that Leja sequence is cached across create_basis calls."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = LejaLagrangeFactory(marginal, bkd)

        # First call creates the Leja sequence
        basis1 = factory.create_basis()
        basis1.set_nterms(3)
        samples1, _ = basis1.quadrature_rule()

        # Second call should reuse the cached sequence
        basis2 = factory.create_basis()
        basis2.set_nterms(3)
        samples2, _ = basis2.quadrature_rule()

        # Same samples (nested property of Leja)
        bkd.assert_allclose(samples1, samples2, rtol=1e-12)

    def test_finite_discrete_measure_limits_the_points(
        self, numpy_bkd: NumpyBkd
    ) -> None:
        """Binomial(5, 0.3) has 6 support points, so 6 Leja points and
        no more; the 6-point rule integrates degree 5 exactly."""
        bkd = numpy_bkd
        marginal = ScipyDiscreteMarginal(stats.binom(5, 0.3), bkd)
        basis = LejaLagrangeFactory(marginal, bkd).create_basis()
        basis.set_nterms(6)
        samples, weights = basis.quadrature_rule()
        assert samples.shape == (1, 6)
        # E[X^5] of Binomial(5, 0.3), summed over its masses
        moment = sum(stats.binom(5, 0.3).pmf(k) * k**5 for k in range(6))
        bkd.assert_allclose(
            bkd.sum(weights[:, 0] * samples[0] ** 5, axis=0),
            bkd.asarray(moment),
            rtol=1e-10,
        )
        with pytest.raises(ValueError, match="nterms=7 exceeds max_nterms=6"):
            basis.set_nterms(7)


class TestLejaWeightingAndObjectiveInjection:
    """The factory takes the weighting and objective it should use.

    A caller who wants a weighting the library does not name, or the
    two-point objective, constructs it and passes it. Nothing here
    enumerates the available implementations, so adding one needs no
    change to this factory.
    """

    def test_default_weighting_is_christoffel(self, numpy_bkd: NumpyBkd) -> None:
        """Passing nothing matches passing the default explicitly."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        default = LejaLagrangeFactory(marginal, numpy_bkd).create_basis()
        explicit = LejaLagrangeFactory(
            marginal, numpy_bkd, weighting=ChristoffelWeighting(numpy_bkd)
        ).create_basis()
        default.set_nterms(6)
        explicit.set_nterms(6)
        numpy_bkd.assert_allclose(
            default.quadrature_rule()[0],
            explicit.quadrature_rule()[0],
            atol=1e-12,
        )

    def test_injected_weighting_drives_the_placement(self, numpy_bkd: NumpyBkd) -> None:
        """The points must come from the weighting that was passed.

        Asserting only that the object was called would pass for a
        factory that called it and then ignored the result, so this
        pins the points themselves: a weighting reporting a constant
        selects differently from the Christoffel one, and every point
        after the seed differs.
        """
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)

        class _ConstantWeighting:
            """Weights every candidate equally."""

            def __init__(self, bkd: NumpyBkd) -> None:
                self._bkd = bkd

            def bkd(self) -> NumpyBkd:
                return self._bkd

            def __call__(
                self, samples: NDArray[Any], basis_values: NDArray[Any]
            ) -> NDArray[Any]:
                return self._bkd.ones((samples.shape[1], 1))

            def jacobian(
                self,
                samples: NDArray[Any],
                basis_values: NDArray[Any],
                basis_jacobians: NDArray[Any],
            ) -> NDArray[Any]:
                return self._bkd.zeros((samples.shape[1], 1))

        def points(weighting: LejaWeightingProtocol[NDArray[Any]]) -> NDArray[Any]:
            basis = LejaLagrangeFactory(
                marginal, numpy_bkd, weighting=weighting
            ).create_basis()
            basis.set_nterms(5)
            return numpy_bkd.flatten(basis.quadrature_rule()[0])

        christoffel = points(ChristoffelWeighting(numpy_bkd))
        constant = points(_ConstantWeighting(numpy_bkd))

        assert constant.shape[0] == christoffel.shape[0]
        differences = [
            abs(float(constant[i]) - float(christoffel[i]))
            for i in range(1, christoffel.shape[0])
        ]
        assert max(differences) > 1e-6

    def test_rejects_a_weighting_that_is_not_one(self, numpy_bkd: NumpyBkd) -> None:
        """Checked at construction, not at first use."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        with pytest.raises(TypeError, match="LejaWeightingProtocol"):
            LejaLagrangeFactory(marginal, numpy_bkd, weighting="christoffel")  # type: ignore[arg-type]

    def test_two_point_objective_places_different_points(
        self, numpy_bkd: NumpyBkd
    ) -> None:
        """The objective must be the one that was passed.

        Both objectives return the requested number of points inside
        the domain, so a count and a bounds check pass either way.
        What separates them is where the points go: the two-point
        objective optimizes a pair at a time and places them
        symmetrically about the domain's centre, which the
        one-at-a-time objective does not.
        """
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)

        def points(
            objective_class: Optional[Type[LejaObjective[NDArray[Any]]]],
        ) -> NDArray[Any]:
            basis = LejaLagrangeFactory(
                marginal, numpy_bkd, objective_class=objective_class
            ).create_basis()
            basis.set_nterms(7)
            return numpy_bkd.flatten(basis.quadrature_rule()[0])

        default = points(None)
        two_point = points(TwoPointLejaObjective)

        assert two_point.shape[0] == 7
        # Same seed, then the sequences part.
        assert abs(float(two_point[3]) - float(default[3])) > 1e-3
        # Pairs straddle the centre: each is the other's reflection.
        for lo, hi in ((3, 4), (5, 6)):
            reflected = 1.0 - float(two_point[lo])
            assert abs(float(two_point[hi]) - reflected) < 1e-3


class TestLejaDomainHandling:
    """Leja points land in, and spread across, the marginal's support.

    The sequence is generated on the polynomial's canonical domain and
    then mapped to the user domain, so these use marginals whose
    support differs from that canonical domain. A marginal where the
    two coincide exercises the mapping as an identity and so says
    nothing about it.

    Generating a sequence costs roughly a second per handful of points
    and grows superlinearly, so the counts here are the smallest that
    still separate a correctly placed sequence from a misplaced one.
    """

    # Enough for a sequence to have spread over its support and for the
    # Lebesgue constant to be meaningful, while staying inside the
    # superlinear cost of generating one.
    _NTERMS = 20

    # Equivariance holds point by point, so fewer points test it as
    # sharply; each of those tests computes several sequences.
    _NEQUIVARIANCE = 10

    @staticmethod
    def _points(
        bkd: Backend[Array], marginal: MarginalProtocol[Array], nterms: int
    ) -> Array:
        basis = LejaLagrangeFactory(marginal, bkd).create_basis()
        basis.set_nterms(nterms)
        return bkd.flatten(basis.quadrature_rule()[0])

    @pytest.mark.parametrize("lower,upper", [(0.0, 1.0), (2.0, 4.0), (-5.0, -3.0)])
    def test_bounded_points_span_their_support(
        self, bkd: Backend[Array], lower: float, upper: float
    ) -> None:
        """Inside the support, and reaching out towards both ends.

        Both halves are asserted from one sequence because neither
        alone is worth much: containment passes for points crowded into
        a corner, and spread passes for points outside the support.
        """
        points = self._points(
            bkd,
            UniformMarginal(lower=lower, upper=upper, bkd=bkd),
            self._NTERMS,
        )
        low = float(bkd.min(points))
        high = float(bkd.max(points))
        width = upper - lower
        assert low >= lower - 1e-9
        assert high <= upper + 1e-9
        # Leja takes the endpoints early, so even a short sequence
        # reaches close to both.
        assert low < lower + 0.05 * width
        assert high > upper - 0.05 * width

    def test_uniform_points_are_affine_images_of_each_other(
        self, bkd: Backend[Array]
    ) -> None:
        """The sharpest available check on where the points go.

        Leja selection commutes with an affine reparameterization, so
        two Uniform marginals give point sets related by the exact
        affine map between their supports. This pins every point rather
        than the extremes, needs no claim about what the distribution
        should be, and holds term by term rather than asymptotically.
        """
        reference = self._points(
            bkd,
            UniformMarginal(lower=-1.0, upper=1.0, bkd=bkd),
            self._NEQUIVARIANCE,
        )
        for lower, upper in [(0.0, 1.0), (2.0, 4.0), (-5.0, -3.0)]:
            mapped = self._points(
                bkd,
                UniformMarginal(lower=lower, upper=upper, bkd=bkd),
                self._NEQUIVARIANCE,
            )
            # canonical [-1, 1] -> [lower, upper]
            expected = lower + (reference + 1.0) * (upper - lower) / 2.0
            bkd.assert_allclose(mapped, expected, atol=1e-12)

    def test_gaussian_points_are_affine_images_of_standard(
        self, bkd: Backend[Array]
    ) -> None:
        """The same equivariance where the support is unbounded."""
        reference = self._points(
            bkd, GaussianMarginal(0.0, 1.0, bkd), self._NEQUIVARIANCE
        )
        mapped = self._points(bkd, GaussianMarginal(5.0, 2.0, bkd), self._NEQUIVARIANCE)
        bkd.assert_allclose(mapped, 5.0 + 2.0 * reference, atol=1e-10)

    def test_interpolation_is_well_conditioned(self, bkd: Backend[Array]) -> None:
        """The property Christoffel weighting is chosen to provide.

        The Lebesgue constant, max over x of sum_i |L_i(x)|, bounds how
        much the interpolant amplifies its data. For Christoffel
        weighted nodes it grows slowly with the node count; nodes
        crowded into part of their domain make it explode, so a loose
        bound separates the two without pinning a value that depends on
        the count.
        """
        basis = LejaLagrangeFactory(
            UniformMarginal(lower=0.0, upper=1.0, bkd=bkd), bkd
        ).create_basis()
        basis.set_nterms(self._NTERMS)
        nodes = bkd.flatten(basis.quadrature_rule()[0])
        grid = bkd.linspace(float(bkd.min(nodes)), float(bkd.max(nodes)), 200)
        values = basis(bkd.reshape(grid, (1, -1)))
        constant = float(bkd.max(bkd.sum(bkd.abs(values), axis=1)))
        assert constant < 50.0

    def test_semibounded_points_respect_their_lower_bound(
        self, bkd: Backend[Array]
    ) -> None:
        """A Gamma marginal is bounded below and unbounded above."""
        from pyapprox.probability.univariate import GammaMarginal

        points = self._points(bkd, GammaMarginal(2.0, bkd=bkd), self._NTERMS)
        assert float(bkd.min(points)) >= 0.0

    def test_beta_points_lie_in_support(self, bkd: Backend[Array]) -> None:
        """A skewed bounded marginal, whose transform is not affine."""
        points = self._points(bkd, BetaMarginal(2.0, 5.0, bkd), self._NTERMS)
        assert float(bkd.min(points)) >= 0.0
        assert float(bkd.max(points)) <= 1.0

    @pytest.mark.parametrize("objective_class", [None, TwoPointLejaObjective])
    def test_every_objective_searches_the_canonical_domain(
        self,
        numpy_bkd: NumpyBkd,
        objective_class: Optional[Type[LejaObjective[NDArray[Any]]]],
    ) -> None:
        """Bounds reach the objective and the initial point together.

        ``LejaSequence1D`` passes one ``bounds`` to whichever objective
        it is given and also seeds the sequence at their midpoint, so
        the domain a sequence searches is a property of the sequence
        rather than of the objective. The tests above go through
        ``LejaLagrangeFactory``, which always takes the default
        objective; this covers the alternative against the same
        contract, so a second objective cannot silently search
        elsewhere.

        One backend is enough: the question is which interval is
        searched, which no backend affects.
        """
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        pairing = exact_polynomial_for_marginal(marginal, numpy_bkd)
        assert pairing is not None
        sequence = LejaSequence1D(
            numpy_bkd,
            pairing.polynomial,
            ChristoffelWeighting(numpy_bkd),
            bounds=(-1.0, 1.0),
            optimizer=ScipyTrustConstr(BackendCoordinates(numpy_bkd)),
            objective_class=objective_class,
        )
        # The sequence searches the canonical domain, so its points
        # must span it rather than sit in part of it.
        points = numpy_bkd.flatten(sequence.quadrature_rule(7)[0])
        assert float(numpy_bkd.min(points)) < -0.9
        assert float(numpy_bkd.max(points)) > 0.9

    def test_injected_optimizer_places_the_points(self, numpy_bkd: NumpyBkd) -> None:
        """The factory hands its ``optimizer`` to the Leja sequence.

        A counting optimizer around trust-constr must run while points
        are placed, and the points must match the default optimizer's.
        """
        counting = _CountingOptimizer(ScipyTrustConstr(BackendCoordinates(numpy_bkd)))

        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        injected = LejaLagrangeFactory(
            marginal, numpy_bkd, optimizer=counting
        ).create_basis()
        default = LejaLagrangeFactory(marginal, numpy_bkd).create_basis()
        injected.set_nterms(5)
        default.set_nterms(5)
        assert counting.nruns > 0
        numpy_bkd.assert_allclose(
            injected.quadrature_rule()[0], default.quadrature_rule()[0], rtol=1e-12
        )


# =============================================================================
# ClenshawCurtisLagrangeFactory tests
# =============================================================================


class TestClenshawCurtisLagrangeFactory:
    """Tests for ClenshawCurtisLagrangeFactory."""

    def test_factory_implements_protocol(self, bkd: Backend[Array]) -> None:
        """Test that factory implements BasisFactoryProtocol."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        assert isinstance(factory, BasisFactoryProtocol)

    def test_uniform_marginal_quadrature_in_user_domain(
        self, bkd: Backend[Array]
    ) -> None:
        """Test that Uniform[0,1] returns quadrature points in [0,1]."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)  # 2^2 + 1 = 5
        samples, weights = basis.quadrature_rule()

        # Samples should be in [0, 1]
        min_val = float(bkd.min(samples))
        max_val = float(bkd.max(samples))

        assert min_val >= 0.0
        assert max_val <= 1.0

    def test_uniform_marginal_integration_mean(self, bkd: Backend[Array]) -> None:
        """Test that integration of x over [0,1] gives mean=0.5."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(5)  # 2^2 + 1 = 5
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = x over [0, 1] with uniform density
        # Expected mean = 0.5
        x = samples[0, :]
        mean = float(bkd.sum(x * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([mean]),
            bkd.asarray([0.5]),
            rtol=1e-12,
        )

    def test_uniform_marginal_integration_variance(self, bkd: Backend[Array]) -> None:
        """Test that integration of (x-0.5)^2 over [0,1] gives variance=1/12."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        basis = factory.create_basis()
        basis.set_nterms(9)  # 2^3 + 1 = 9 for higher accuracy
        samples, weights = basis.quadrature_rule()

        # Integrate f(x) = (x - 0.5)^2 over [0, 1] with uniform density
        # Expected variance = 1/12
        x = samples[0, :]
        variance = float(bkd.sum((x - 0.5) ** 2 * weights[:, 0]))

        bkd.assert_allclose(
            bkd.asarray([variance]),
            bkd.asarray([1.0 / 12.0]),
            rtol=1e-12,
        )

    def test_points_are_nested(self, bkd: Backend[Array]) -> None:
        """Test that CC points at level l are subset of points at level l+1."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)
        basis = factory.create_basis()

        # Test nesting for levels 0 through 3
        for npoints_curr, npoints_next in [(1, 3), (3, 5), (5, 9)]:
            basis.set_nterms(npoints_curr)
            pts_curr, _ = basis.quadrature_rule()

            basis.set_nterms(npoints_next)
            pts_next, _ = basis.quadrature_rule()

            # Every point at current level should exist at next level
            for i in range(npoints_curr):
                pt = float(pts_curr[0, i])
                found = any(
                    abs(float(pts_next[0, j]) - pt) < 1e-12 for j in range(npoints_next)
                )
                assert found, (
                    f"Point {pt} at level with {npoints_curr} pts "
                    f"not found at level with {npoints_next} pts"
                )

    def test_weights_sum_to_one(self, bkd: Backend[Array]) -> None:
        """Test that weights sum to 1 (probability measure)."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)
        basis = factory.create_basis()

        for npoints in [1, 3, 5, 9, 17]:
            basis.set_nterms(npoints)
            _, weights = basis.quadrature_rule()
            weight_sum = float(bkd.sum(weights))
            bkd.assert_allclose(
                bkd.asarray([weight_sum]),
                bkd.asarray([1.0]),
                rtol=1e-12,
            )

    def test_uniform_marginal_any_interval_moments(self, bkd: Backend[Array]) -> None:
        """Uniform[2, 5] gives mean 3.5 and variance 0.75 to 1e-12."""
        marginal = UniformMarginal(lower=2.0, upper=5.0, bkd=bkd)
        basis = ClenshawCurtisLagrangeFactory(marginal, bkd).create_basis()
        basis.set_nterms(9)
        samples, weights = basis.quadrature_rule()
        x = samples[0, :]
        mean = bkd.sum(x * weights[:, 0])
        variance = bkd.sum((x - 3.5) ** 2 * weights[:, 0])
        bkd.assert_allclose(bkd.stack([mean, variance]), bkd.asarray([3.5, 0.75]))

    @pytest.mark.parametrize(
        "make_marginal",
        [
            lambda bkd: BetaMarginal(alpha=2.0, beta=5.0, bkd=bkd),
            lambda bkd: GaussianMarginal(mean=5.0, stdev=2.0, bkd=bkd),
        ],
        ids=["beta", "gaussian"],
    )
    def test_non_uniform_marginal_rejected(
        self,
        bkd: Backend[Array],
        make_marginal: Any,
    ) -> None:
        """A non-uniform marginal is refused at construction.

        CC weights are uniform probability weights, so mapping the points
        onto Beta(2, 5) gave the mean 0.5 (exact 2/7), and onto N(5, 4)
        the variance 4/3 (exact 4), with no error.
        """
        with pytest.raises(ValueError, match="uniform"):
            ClenshawCurtisLagrangeFactory(make_marginal(bkd), bkd)

    def test_factory_creates_independent_bases(self, bkd: Backend[Array]) -> None:
        """Test that each create_basis() call returns independent bases."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        basis1 = factory.create_basis()
        basis2 = factory.create_basis()

        # Set different nterms (both must be valid CC sizes: 1, 3, 5, 9, ...)
        basis1.set_nterms(3)
        basis2.set_nterms(9)

        # They should have different numbers of samples
        samples1, _ = basis1.quadrature_rule()
        samples2, _ = basis2.quadrature_rule()

        assert samples1.shape[1] == 3
        assert samples2.shape[1] == 9

    def test_quadrature_caching(self, bkd: Backend[Array]) -> None:
        """Test that CC quadrature rule is cached for efficiency."""
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        factory = ClenshawCurtisLagrangeFactory(marginal, bkd)

        # Create two bases from the same factory
        basis1 = factory.create_basis()
        basis2 = factory.create_basis()

        basis1.set_nterms(5)
        basis2.set_nterms(5)

        samples1, weights1 = basis1.quadrature_rule()
        samples2, weights2 = basis2.quadrature_rule()

        # Same samples and weights due to caching
        bkd.assert_allclose(samples1, samples2, rtol=1e-12)
        bkd.assert_allclose(weights1, weights2, rtol=1e-12)


# =============================================================================
# Injected marginal pairing
# =============================================================================


class _ShiftedLegendre:
    """Pairs every marginal with Legendre mapped onto [0, 2]."""

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        return MarginalPolynomial(
            LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 2.0)
        )


class _CountingPairing:
    """The default pairing, counting its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        self.calls += 1
        return DefaultPairing[Array]().pair(marginal, bkd)


class TestInjectedPairing:
    """A pairing passed to a factory chooses its polynomial or map.

    Under ``_ShiftedLegendre`` a U(0, 1) marginal is treated as U(0, 2),
    so a one-point rule sits at 1 instead of 0.5.
    """

    def test_gauss_factory(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        basis = GaussLagrangeFactory(marginal, bkd, _ShiftedLegendre()).create_basis()
        basis.set_nterms(1)
        bkd.assert_allclose(
            basis.quadrature_rule()[0], bkd.asarray([[1.0]]), rtol=1e-14
        )

    def test_clenshaw_curtis_factory(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        basis = ClenshawCurtisLagrangeFactory(
            marginal, bkd, _ShiftedLegendre()
        ).create_basis()
        basis.set_nterms(3)
        bkd.assert_allclose(
            bkd.sort(bkd.flatten(basis.quadrature_rule()[0])),
            bkd.asarray([0.0, 1.0, 2.0]),
            atol=1e-14,
        )

    def test_leja_factory_uses_the_pairing(self, numpy_bkd: NumpyBkd) -> None:
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        pairing = _CountingPairing()
        injected = LejaLagrangeFactory(marginal, numpy_bkd, pairing=pairing)
        default = LejaLagrangeFactory(marginal, numpy_bkd)
        points = []
        for factory in (injected, default):
            basis = factory.create_basis()
            basis.set_nterms(3)
            points.append(basis.quadrature_rule()[0])
        assert pairing.calls == 1
        numpy_bkd.assert_allclose(points[0], points[1], rtol=1e-12)

    def test_canonical_sequence_uses_the_pairing(self, numpy_bkd: NumpyBkd) -> None:
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=numpy_bkd)
        pairing = _CountingPairing()
        canonical_leja_sequence(marginal, numpy_bkd, pairing=pairing)
        assert pairing.calls == 1

    def test_rejects_non_pairing(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(lower=0.0, upper=1.0, bkd=bkd)
        with pytest.raises(TypeError, match="MarginalPairingProtocol"):
            GaussLagrangeFactory(marginal, bkd, object())  # type: ignore[arg-type]
