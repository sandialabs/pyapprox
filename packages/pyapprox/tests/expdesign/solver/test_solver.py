"""
Tests for OED solvers.

Tests cover:
- Relaxed solver optimization
- Brute-force solver correctness
- Consistency between solvers
- Constraint satisfaction
"""

import numpy as np
import pytest

from pyapprox.expdesign.design_space import BoxBudgetDesignSpace
from pyapprox.expdesign.likelihood import GaussianOEDInnerLoopLikelihood
from pyapprox.expdesign.objective import KLOEDObjective
from pyapprox.expdesign.solver import (
    BruteForceKLOEDSolver,
    RelaxedKLOEDSolver,
    RelaxedOEDConfig,
    solve_kl_oed,
)
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.minimize.multistart_runs import MultiStart
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ScipyTrustConstr,
)
from pyapprox.util.backends.protocols import Array, Backend


def _trust_constr(bkd: Backend[Array], maxiter: int) -> ScipyTrustConstr[Array]:
    """SciPy's trust-constr on ``bkd``'s arrays, capped at ``maxiter``."""
    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=maxiter)


class TestRelaxedKLOEDSolver:
    """Base test class for relaxed solver."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd):
        self._nobs = 4
        self._ninner = 20
        self._nouter = 15

        np.random.seed(123)
        self._noise_variances = bkd.asarray(np.array([0.1, 0.15, 0.2, 0.12]))
        self._outer_shapes = bkd.asarray(np.random.randn(self._nobs, self._nouter))
        self._inner_shapes = bkd.asarray(np.random.randn(self._nobs, self._ninner))
        self._latent_samples = bkd.asarray(np.random.randn(self._nobs, self._nouter))

        self._inner_likelihood = GaussianOEDInnerLoopLikelihood(
            self._noise_variances, bkd
        )

        self._objective = KLOEDObjective(
            self._inner_likelihood,
            self._outer_shapes,
            self._latent_samples,
            self._inner_shapes,
            None,
            None,
            bkd,
        )

    def test_weights_sum_to_one(self, bkd):
        """Test that optimal weights sum to 1."""
        solver = RelaxedKLOEDSolver(self._objective, optimizer=_trust_constr(bkd, 50))
        weights, _ = solver.solve()

        weight_sum = bkd.sum(weights)
        expected = bkd.asarray(1.0)
        bkd.assert_allclose(weight_sum.reshape(-1), expected.reshape(-1), rtol=1e-4)

    def test_weights_in_bounds(self, bkd):
        """Test that weights are in [0, 1]."""
        solver = RelaxedKLOEDSolver(self._objective, optimizer=_trust_constr(bkd, 50))
        weights, _ = solver.solve()

        assert bkd.to_bool(bkd.all(weights >= -1e-6))
        assert bkd.to_bool(bkd.all(weights <= 1 + 1e-6))

    def test_weight_floor_enforced(self, bkd):
        """Inactive weights sit at the floor, not below it."""
        floor = 1e-4
        config = RelaxedOEDConfig(weight_floor=floor)
        solver = RelaxedKLOEDSolver(
            self._objective, config, optimizer=_trust_constr(bkd, 50)
        )
        weights, _ = solver.solve()

        # trust-constr satisfies bounds to within its own tolerance.
        assert bkd.to_bool(bkd.all(weights >= floor * (1 - 1e-6)))

    def test_custom_initial_weights(self, bkd):
        """Test solver with custom initial weights."""
        solver = RelaxedKLOEDSolver(self._objective, optimizer=_trust_constr(bkd, 50))

        # Non-uniform initial weights
        init_weights = bkd.asarray([[0.4], [0.3], [0.2], [0.1]])
        weights, eig = solver.solve(init_weights)

        assert weights.shape == (self._nobs, 1)
        assert np.isfinite(eig)

    def test_nondefault_optimizer(self, bkd: Backend[Array]) -> None:
        """An injected optimizer is used, and serves repeated solves: it
        holds only options, so a second solve gives the same design."""
        optimizer = _trust_constr(bkd, 40)
        solver = RelaxedKLOEDSolver(self._objective, optimizer=optimizer)
        assert solver.optimizer() is optimizer
        weights, eig = solver.solve()
        weights_again, eig_again = solver.solve()

        assert weights.shape == (self._nobs, 1)
        assert np.isfinite(eig)
        bkd.assert_allclose(
            bkd.sum(weights).reshape(-1),
            bkd.asarray([1.0]),
            rtol=1e-4,
        )
        bkd.assert_allclose(weights_again, weights, rtol=1e-12)
        bkd.assert_allclose(bkd.asarray([eig_again]), bkd.asarray([eig]), rtol=1e-12)

    def test_default_optimizer(self, bkd: Backend[Array]) -> None:
        """Without an injected optimizer the solver reports None and
        solves with its default, trust-constr."""
        solver = RelaxedKLOEDSolver(self._objective)
        assert solver.optimizer() is None
        assert isinstance(solver.default_optimizer(), ScipyTrustConstr)
        weights, eig = solver.solve()
        bkd.assert_allclose(bkd.sum(weights).reshape(-1), bkd.asarray([1.0]), rtol=1e-4)
        assert np.isfinite(eig)

    def test_rejects_non_optimizer(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="RelaxedOEDOptimizerProtocol"):
            RelaxedKLOEDSolver(
                self._objective,
                optimizer=object(),  # type: ignore[arg-type]
            )

    @pytest.mark.slow_on("NumpyBkd")
    def test_multistart_optimizer(self, bkd: Backend[Array]) -> None:
        """Multistart via an injected MultiStart: EIG >= the
        single-start EIG, weights on the simplex."""

        def simplex_sampler(
            formulation: Formulation[Array, Array, object],
            rng: np.random.Generator,
        ) -> Array:
            raw = rng.exponential(size=(self._nobs, 1))
            return bkd.asarray(raw / raw.sum())

        solver = RelaxedKLOEDSolver(self._objective, optimizer=_trust_constr(bkd, 50))
        weights_single, eig_single = solver.solve()

        multistart = MultiStart(
            _trust_constr(bkd, 50),
            nstarts=3,
            sampler=simplex_sampler,
            seed=42,
        )
        solver_ms = RelaxedKLOEDSolver(self._objective, optimizer=multistart)
        weights_ms, eig_ms = solver_ms.solve()

        bkd.assert_allclose(
            bkd.sum(weights_ms).reshape(-1),
            bkd.asarray([1.0]),
            rtol=1e-4,
        )
        # Multi-start EIG should be >= single-start (or very close)
        assert eig_ms >= eig_single - 1e-6

    def test_solver_accessors(self, bkd):
        """Test bkd() and nobs() accessors."""
        solver = RelaxedKLOEDSolver(self._objective)
        assert solver.nobs() == self._nobs
        assert solver.bkd() is not None

    def test_default_design_space_unchanged(self, bkd: Backend[Array]) -> None:
        """The default is the floored simplex, giving identical optima."""
        config = RelaxedOEDConfig(weight_floor=1e-4)
        optimizer = _trust_constr(bkd, 50)
        default = RelaxedKLOEDSolver(self._objective, config, optimizer)
        space = default.design_space()
        assert isinstance(space, BoxBudgetDesignSpace)
        assert space.budget() == 1.0
        assert space.lower() == 1e-4
        assert space.upper() == 1.0
        bkd.assert_allclose(
            space.initial(), bkd.full((self._nobs, 1), 1.0 / self._nobs)
        )
        explicit = RelaxedKLOEDSolver(
            self._objective,
            config,
            optimizer,
            design_space=BoxBudgetDesignSpace(
                self._nobs, 1.0, bkd, lower=1e-4, upper=1.0
            ),
        )
        weights_default, eig_default = default.solve()
        weights_explicit, eig_explicit = explicit.solve()
        bkd.assert_allclose(weights_explicit, weights_default, rtol=1e-12)
        bkd.assert_allclose(
            bkd.asarray([eig_explicit]), bkd.asarray([eig_default]), rtol=1e-12
        )

    def test_budget_other_than_one(self, bkd: Backend[Array]) -> None:
        """A budget of 2 starts feasible and returns weights spending it."""
        space = BoxBudgetDesignSpace(self._nobs, 2.0, bkd, lower=1e-6, upper=1.0)
        solver = RelaxedKLOEDSolver(
            self._objective,
            optimizer=_trust_constr(bkd, 50),
            design_space=space,
        )
        bkd.assert_allclose(
            bkd.sum(space.initial(), axis=0), bkd.asarray([2.0]), rtol=1e-12
        )
        weights, eig = solver.solve()
        bkd.assert_allclose(bkd.sum(weights, axis=0), bkd.asarray([2.0]), rtol=1e-4)
        assert bkd.to_bool(bkd.all(weights >= 1e-6 * (1 - 1e-6)))
        assert bkd.to_bool(bkd.all(weights <= 1.0 + 1e-6))
        assert np.isfinite(eig)

    def test_rejects_mismatched_design_space(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError):
            RelaxedKLOEDSolver(
                self._objective,
                design_space=BoxBudgetDesignSpace(self._nobs + 1, 1.0, bkd),
            )

    def test_rejects_non_design_space(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError):
            RelaxedKLOEDSolver(
                self._objective,
                design_space=bkd.ones((self._nobs, 2)),
            )


class TestBruteForceKLOEDSolver:
    """Base test class for brute-force solver."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd):
        self._nobs = 4
        self._ninner = 15
        self._nouter = 10

        np.random.seed(456)
        self._noise_variances = bkd.asarray(np.array([0.1, 0.15, 0.2, 0.12]))
        self._outer_shapes = bkd.asarray(np.random.randn(self._nobs, self._nouter))
        self._inner_shapes = bkd.asarray(np.random.randn(self._nobs, self._ninner))
        self._latent_samples = bkd.asarray(np.random.randn(self._nobs, self._nouter))

        self._inner_likelihood = GaussianOEDInnerLoopLikelihood(
            self._noise_variances, bkd
        )

        self._objective = KLOEDObjective(
            self._inner_likelihood,
            self._outer_shapes,
            self._latent_samples,
            self._inner_shapes,
            None,
            None,
            bkd,
        )

    def test_brute_force_k1(self, bkd):
        """Test brute-force with k=1."""
        solver = BruteForceKLOEDSolver(self._objective)
        weights, eig, indices = solver.solve(k=1)

        assert weights.shape == (self._nobs, 1)
        assert len(indices) == 1
        assert np.isfinite(eig)

        # Weight should be 1 at selected index
        weights_np = bkd.to_numpy(weights)
        bkd.assert_allclose(
            bkd.asarray([weights_np[indices[0], 0]]),
            bkd.asarray([1.0]),
            rtol=1e-7,
        )

    def test_brute_force_k2(self, bkd):
        """Test brute-force with k=2."""
        solver = BruteForceKLOEDSolver(self._objective)
        weights, eig, indices = solver.solve(k=2)

        assert weights.shape == (self._nobs, 1)
        assert len(indices) == 2
        assert np.isfinite(eig)

        # Weights should be 1.0 at selected indices (selection indicator)
        weights_np = bkd.to_numpy(weights)
        for idx in indices:
            bkd.assert_allclose(
                bkd.asarray([weights_np[idx, 0]]),
                bkd.asarray([1.0]),
                rtol=1e-7,
            )

    def test_brute_force_k_equals_n(self, bkd):
        """Test brute-force with k=nobs (select all)."""
        solver = BruteForceKLOEDSolver(self._objective)
        weights, eig, indices = solver.solve(k=self._nobs)

        assert len(indices) == self._nobs

        # All weights should be 1.0 (all selected)
        bkd.assert_allclose(weights, bkd.ones((self._nobs, 1)), rtol=1e-7)

    def test_brute_force_invalid_k(self, bkd):
        """Test that invalid k raises error."""
        solver = BruteForceKLOEDSolver(self._objective)

        with pytest.raises(ValueError):
            solver.solve(k=0)

        with pytest.raises(ValueError):
            solver.solve(k=self._nobs + 1)

    def test_n_combinations(self, bkd):
        """Test n_combinations calculation."""
        solver = BruteForceKLOEDSolver(self._objective)

        assert solver.n_combinations(1) == 4
        assert solver.n_combinations(2) == 6
        assert solver.n_combinations(3) == 4
        assert solver.n_combinations(4) == 1

    def test_solve_all_k(self, bkd):
        """Test solve_all_k returns results for all k."""
        solver = BruteForceKLOEDSolver(self._objective)
        results = solver.solve_all_k(k_min=1, k_max=3)

        assert len(results) == 3

        for k, weights, eig, indices in results:
            assert len(indices) == k
            assert np.isfinite(eig)

    def test_solve_all_k_default_max(self, bkd):
        """Test solve_all_k with default k_max=None matches explicit."""
        solver = BruteForceKLOEDSolver(self._objective)
        results_default = solver.solve_all_k(k_min=1)
        results_explicit = solver.solve_all_k(k_min=1, k_max=self._nobs)

        assert len(results_default) == len(results_explicit)
        # EIG values should match exactly
        for (k1, _, eig1, idx1), (k2, _, eig2, idx2) in zip(
            results_default, results_explicit
        ):
            assert k1 == k2
            bkd.assert_allclose(bkd.asarray([eig1]), bkd.asarray([eig2]))
            assert idx1 == idx2

    def test_brute_force_accessors(self, bkd):
        """Test bkd() and nobs() accessors."""
        solver = BruteForceKLOEDSolver(self._objective)
        assert solver.nobs() == self._nobs
        assert solver.bkd() is not None


class TestSolverConsistency:
    """Tests comparing relaxed and brute-force solvers."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd):
        # Small problem for tractable brute-force
        self._nobs = 3
        self._ninner = 15
        self._nouter = 12

        np.random.seed(789)
        self._noise_variances = bkd.asarray(np.array([0.1, 0.15, 0.2]))
        self._outer_shapes = bkd.asarray(np.random.randn(self._nobs, self._nouter))
        self._inner_shapes = bkd.asarray(np.random.randn(self._nobs, self._ninner))
        self._latent_samples = bkd.asarray(np.random.randn(self._nobs, self._nouter))

        self._inner_likelihood = GaussianOEDInnerLoopLikelihood(
            self._noise_variances, bkd
        )

        self._objective = KLOEDObjective(
            self._inner_likelihood,
            self._outer_shapes,
            self._latent_samples,
            self._inner_shapes,
            None,
            None,
            bkd,
        )


class TestSolveKLOED:
    """Test the solve_kl_oed convenience function."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd):
        self._nobs = 4
        self._ninner = 20
        self._nouter = 15

        np.random.seed(123)
        self._noise_variances = bkd.asarray(np.array([0.1, 0.15, 0.2, 0.12]))
        self._outer_shapes = bkd.asarray(np.random.randn(self._nobs, self._nouter))
        self._inner_shapes = bkd.asarray(np.random.randn(self._nobs, self._ninner))
        self._latent_samples = bkd.asarray(np.random.randn(self._nobs, self._nouter))

    def test_solve_kl_oed_matches_manual(self, bkd):
        """Test solve_kl_oed matches manual objective+solver pipeline."""
        # Convenience function
        weights_conv, eig_conv = solve_kl_oed(
            self._noise_variances,
            self._outer_shapes,
            self._inner_shapes,
            self._latent_samples,
            bkd,
            optimizer=_trust_constr(bkd, 50),
        )

        # Manual pipeline (same seed -> same data -> same uniform init)
        inner_likelihood = GaussianOEDInnerLoopLikelihood(self._noise_variances, bkd)
        objective = KLOEDObjective(
            inner_likelihood,
            self._outer_shapes,
            self._latent_samples,
            self._inner_shapes,
            None,
            None,
            bkd,
        )
        solver = RelaxedKLOEDSolver(objective, optimizer=_trust_constr(bkd, 50))
        weights_manual, eig_manual = solver.solve()

        # Both should converge to same EIG (same init = uniform)
        bkd.assert_allclose(
            bkd.asarray([eig_conv]),
            bkd.asarray([eig_manual]),
            rtol=1e-4,
        )
        bkd.assert_allclose(weights_conv, weights_manual, rtol=1e-3)
