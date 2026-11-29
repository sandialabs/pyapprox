"""
Tests for minimax and AVaR optimizers.
"""

import pytest

from pyapprox.functions.derivatives import Derivatives
from pyapprox.riskopt.avar import (
    AVaRConstraint,
    AVaRObjective,
    AVaROptimizer,
)
from pyapprox.riskopt.minimax import (
    MinimaxConstraint,
    MinimaxObjective,
    MinimaxOptimizer,
)
from pyapprox.riskopt.optimizer_protocol import RiskOptimizerProtocol
from pyapprox.util.backends.protocols import Array, Backend


class SimpleMultiQoI:
    """Simple multi-output objective for testing: f_i(x) = (x - c_i)^2."""

    def __init__(
        self,
        centers,
        bkd: Backend,
    ) -> None:
        self._centers = centers  # Shape: (nqoi, 1)
        self._bkd = bkd

    def bkd(self) -> Backend:
        return self._bkd

    def nvars(self) -> int:
        return 1

    def nqoi(self) -> int:
        return self._centers.shape[0]

    def __call__(self, sample):
        """Evaluate (x - c_i)^2 for all centers."""
        x = sample[0, 0]
        return (x - self._centers) ** 2

    def jacobian(self, sample):
        """Jacobian: 2(x - c_i)."""
        x = sample[0, 0]
        return 2 * (x - self._centers)

    def derivatives(self):
        return Derivatives.first_order(jacobian=self.jacobian)


class TestMinimaxOptimizer:
    """Base class for minimax optimizer tests."""

    def test_minimax_symmetric_objectives(self, bkd) -> None:
        """Minimax of symmetric objectives should be at center."""
        # f_1 = (x-1)^2, f_2 = (x+1)^2
        # Minimax occurs at x=0 with t=1
        centers = bkd.asarray([[-1.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-3.0, 3.0]])

        optimizer = MinimaxOptimizer(model, bounds)
        result = optimizer.minimize()
        optima = result.optima()

        x_opt = optimizer.extract_original_variables(optima)
        t_opt = optimizer.get_minimax_value(optima)

        assert result.success()
        assert bkd.allclose(x_opt, bkd.zeros((1, 1)), atol=1e-3)
        assert bkd.allclose(t_opt, bkd.ones((1, 1)), atol=1e-3)

    def test_minimax_asymmetric_objectives(self, bkd) -> None:
        """Minimax of asymmetric objectives."""
        # f_1 = (x-0)^2, f_2 = (x-2)^2
        # Minimax occurs at x=1 with t=1
        centers = bkd.asarray([[0.0], [2.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-3.0, 5.0]])

        optimizer = MinimaxOptimizer(model, bounds)
        result = optimizer.minimize()
        optima = result.optima()

        x_opt = optimizer.extract_original_variables(optima)
        t_opt = optimizer.get_minimax_value(optima)

        assert result.success()
        assert bkd.allclose(x_opt, bkd.ones((1, 1)), atol=1e-3)
        assert bkd.allclose(t_opt, bkd.ones((1, 1)), atol=1e-3)

    def test_minimax_three_objectives(self, bkd) -> None:
        """Minimax with three objectives."""
        # f_1 = (x+1)^2, f_2 = x^2, f_3 = (x-1)^2
        # At x=0: f = [1, 0, 1], max = 1
        centers = bkd.asarray([[-1.0], [0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-2.0, 2.0]])

        optimizer = MinimaxOptimizer(model, bounds)
        result = optimizer.minimize()
        optima = result.optima()

        x_opt = optimizer.extract_original_variables(optima)
        t_opt = optimizer.get_minimax_value(optima)

        assert result.success()
        assert bkd.allclose(x_opt, bkd.zeros((1, 1)), atol=1e-3)
        assert bkd.allclose(t_opt, bkd.ones((1, 1)), atol=1e-3)


class TestMinimaxObjective:
    """Base class for minimax objective tests."""

    def test_objective_value(self, bkd) -> None:
        """Objective should return t value."""
        obj = MinimaxObjective(nmodel_vars=2, bkd=bkd)

        # [t, x1, x2] = [5.0, 1.0, 2.0]
        sample = bkd.asarray([[5.0], [1.0], [2.0]])
        result = obj(sample)

        expected = bkd.asarray([[5.0]])
        assert bkd.allclose(result, expected)

    def test_objective_jacobian(self, bkd) -> None:
        """Jacobian should be [1, 0, 0, ...]."""
        obj = MinimaxObjective(nmodel_vars=2, bkd=bkd)

        sample = bkd.asarray([[5.0], [1.0], [2.0]])
        jac = obj.jacobian(sample)

        expected = bkd.asarray([[1.0, 0.0, 0.0]])
        assert bkd.allclose(jac, expected)


class TestMinimaxConstraint:
    """Base class for minimax constraint tests."""

    def _make_constraint(self, bkd):
        centers = bkd.asarray([[0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        constraint = MinimaxConstraint(model)
        return constraint

    def test_constraint_values(self, bkd) -> None:
        """Constraint g_i = t - f_i(x) should be computed correctly."""
        constraint = self._make_constraint(bkd)
        # t=2, x=0: f=[0, 1], g=[2, 1]
        sample = bkd.asarray([[2.0], [0.0]])
        result = constraint(sample)

        expected = bkd.asarray([[2.0], [1.0]])
        assert bkd.allclose(result, expected)

    def test_constraint_jacobian(self, bkd) -> None:
        """Jacobian should be [1, -df/dx]."""
        constraint = self._make_constraint(bkd)
        sample = bkd.asarray([[2.0], [0.0]])
        jac_fn = constraint.derivatives().jacobian
        assert jac_fn is not None
        jac = jac_fn(sample)

        # At x=0: df/dx = [0, -2] (for centers [0, 1])
        # Jacobian: [1, 0], [1, 2]
        expected = bkd.asarray([[1.0, 0.0], [1.0, 2.0]])
        assert bkd.allclose(jac, expected)


class TestAVaROptimizer:
    """Base class for AVaR optimizer tests."""

    def test_avar_alpha_zero_equals_mean(self, bkd) -> None:
        """AVaR with alpha=0 should equal the mean."""
        centers = bkd.asarray([[-1.0], [0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-2.0, 2.0]])

        optimizer = AVaROptimizer(model, bounds, alpha=0.0)
        result = optimizer.minimize()
        optima = result.optima()

        avar_val = optimizer.get_avar_value(optima)

        # At x=0: f = [1, 0, 1], mean = 2/3
        expected_mean = bkd.asarray([[2.0 / 3.0]])
        assert result.success()
        assert bkd.allclose(avar_val, expected_mean, atol=1e-3)

    def test_avar_alpha_half(self, bkd) -> None:
        """AVaR with alpha=0.5 averages worst 50%."""
        centers = bkd.asarray([[-1.0], [0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-2.0, 2.0]])

        optimizer = AVaROptimizer(model, bounds, alpha=0.5)
        result = optimizer.minimize()
        optima = result.optima()

        x_opt = optimizer.extract_original_variables(optima)
        avar_val = optimizer.get_avar_value(optima)

        # At x=0: f = [1, 0, 1], sorted=[1, 1, 0], top 50% avg = 1
        assert result.success()
        assert bkd.allclose(x_opt, bkd.zeros((1, 1)), atol=1e-3)
        assert bkd.allclose(avar_val, bkd.ones((1, 1)), atol=1e-2)

    def test_avar_approaches_minimax_for_high_alpha(self, bkd) -> None:
        """AVaR with high alpha should approach minimax."""
        centers = bkd.asarray([[-1.0], [0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        bounds = bkd.asarray([[-2.0, 2.0]])

        # High alpha (near 1)
        optimizer = AVaROptimizer(model, bounds, alpha=0.9)
        result = optimizer.minimize()
        optima = result.optima()

        x_opt = optimizer.extract_original_variables(optima)
        avar_val = optimizer.get_avar_value(optima)

        # Should be close to minimax: x=0, value=1
        assert result.success()
        assert bkd.allclose(x_opt, bkd.zeros((1, 1)), atol=1e-2)
        assert bkd.allclose(avar_val, bkd.ones((1, 1)), atol=0.1)


class TestAVaRObjective:
    """Base class for AVaR objective tests."""

    def test_objective_value_alpha_half(self, bkd) -> None:
        """Test AVaR objective computation."""
        obj = AVaRObjective(nmodel_vars=1, nscenarios=3, alpha=0.5, bkd=bkd)

        # [t, s1, s2, s3, x] = [1.0, 0.5, 0.0, 0.5, 0.0]
        sample = bkd.asarray([[1.0], [0.5], [0.0], [0.5], [0.0]])
        result = obj(sample)

        # AVaR = t + (1/(n*(1-alpha))) * sum(s) = 1 + (1/(3*0.5)) * 1 = 1.667
        expected = bkd.asarray([[1.0 + 2.0 / 3.0]])
        assert bkd.allclose(result, expected)

    def test_objective_jacobian(self, bkd) -> None:
        """Test AVaR objective Jacobian."""
        obj = AVaRObjective(nmodel_vars=1, nscenarios=3, alpha=0.5, bkd=bkd)

        sample = bkd.asarray([[1.0], [0.5], [0.0], [0.5], [0.0]])
        jac = obj.jacobian(sample)

        # Jacobian: [1, c, c, c, 0] where c = 1/(3*0.5) = 2/3
        c = 2.0 / 3.0
        expected = bkd.asarray([[1.0, c, c, c, 0.0]])
        assert bkd.allclose(jac, expected)


class TestAVaRConstraint:
    """Base class for AVaR constraint tests."""

    def _make_constraint(self, bkd):
        centers = bkd.asarray([[-1.0], [0.0], [1.0]])
        model = SimpleMultiQoI(centers, bkd)
        return AVaRConstraint(model)

    def test_constraint_values(self, bkd) -> None:
        """Test constraint g_i = t + s_i - f_i(x)."""
        constraint = self._make_constraint(bkd)
        # At x=0: f = [1, 0, 1]
        # With t=1, s=[0, 0, 0]: g = [0, 1, 0]
        sample = bkd.asarray([[1.0], [0.0], [0.0], [0.0], [0.0]])
        result = constraint(sample)

        expected = bkd.asarray([[0.0], [1.0], [0.0]])
        assert bkd.allclose(result, expected)

    def test_constraint_jacobian_shape(self, bkd) -> None:
        """Test constraint Jacobian shape."""
        constraint = self._make_constraint(bkd)
        sample = bkd.asarray([[1.0], [0.0], [0.0], [0.0], [0.0]])
        jac_fn = constraint.derivatives().jacobian
        assert jac_fn is not None
        jac = jac_fn(sample)

        # Shape: (nqoi, nvars) = (3, 5)
        assert jac.shape == (3, 5)


class TestRiskOptimizerInjection:
    """The risk-measure optimizers run an injected stateless optimizer."""

    def _model(self, bkd: Backend[Array]) -> SimpleMultiQoI:
        return SimpleMultiQoI(bkd.asarray([[-1.0], [0.5], [2.0]]), bkd)

    def _exact_avar(
        self, bkd: Backend[Array], model: SimpleMultiQoI, xs: Array, alpha: float
    ) -> Array:
        """Exact AVaR of the model's equally likely scenarios at each x.

        min_k f_k + sum_i max(f_i - f_k, 0) / (n (1 - alpha)): the
        Rockafellar-Uryasev objective is piecewise linear in t, so its
        minimum sits at one of the scenario values.
        """
        f = model(xs)  # (n, nx)
        n = f.shape[0]
        excess = bkd.maximum(
            f[None, :, :] - f[:, None, :], bkd.zeros((n, n, f.shape[1]))
        )
        return bkd.min(f + bkd.sum(excess, axis=1) / (n * (1.0 - alpha)), axis=0)

    @pytest.mark.parametrize(
        "config, tol",
        [("trust_constr_tight", 1e-5), ("slsqp", 1e-10)],
    )
    def test_slack_recovered_tightly(
        self, bkd: Backend[Array], config: str, tol: float
    ) -> None:
        """With tightened trust-constr or SLSQP injected, the reported
        minimax slack and AVaR match the exact risk at x* to ``tol``.

        Tightened trust-constr (gtol 1e-12, xtol 1e-14, barrier_tol 1e-12)
        brings the interior-point offset to about 1e-6; SLSQP, an
        active-set method, has none.
        """
        from pyapprox.optimization.minimize.scipy.coordinates import (
            BackendCoordinates,
        )
        from pyapprox.optimization.minimize.scipy.scipy_slsqp import ScipySLSQP
        from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
            ScipyTrustConstr,
        )

        coords = BackendCoordinates(bkd)
        optimizer: RiskOptimizerProtocol[Array] = (
            ScipyTrustConstr(coords, gtol=1e-12, xtol=1e-14, barrier_tol=1e-12)
            if config == "trust_constr_tight"
            else ScipySLSQP(coords)
        )
        model = self._model(bkd)
        bounds = bkd.asarray([[-3.0, 3.0]])
        x0 = bkd.zeros((1, 1))

        minimax = MinimaxOptimizer(model, bounds, optimizer=optimizer)
        optima = minimax.minimize(x0).optima()
        x_star = minimax.extract_original_variables(optima)
        bkd.assert_allclose(
            minimax.get_minimax_value(optima),
            bkd.reshape(bkd.max(model(x_star)), (1, 1)),
            atol=tol,
        )
        bkd.assert_allclose(
            minimax.get_minimax_value(optima), bkd.asarray([[2.25]]), atol=tol
        )

        avar = AVaROptimizer(model, bounds, 0.5, optimizer=optimizer)
        optima = avar.minimize(x0).optima()
        x_star = avar.extract_original_variables(optima)
        bkd.assert_allclose(
            bkd.reshape(avar.get_avar_value(optima), (1,)),
            self._exact_avar(bkd, model, x_star, 0.5),
            atol=tol,
        )

    def test_default_reaches_the_analytic_minimax(self, bkd: Backend[Array]) -> None:
        """max_i (x - c_i)^2 over c = (-1, 0.5, 2) is least at the midpoint
        of the extreme centers, x = 0.5, where it equals 1.5^2.

        The slack t is only checked to bound max_i f_i(x*) from above: an
        interior-point method keeps it a barrier-sized distance inside
        the constraint t >= f_i (1.6e-3 here with SciPy's defaults).
        """
        model = self._model(bkd)
        minimax = MinimaxOptimizer(model, bkd.asarray([[-3.0, 3.0]]))
        optima = minimax.minimize(bkd.zeros((1, 1))).optima()
        x_star = minimax.extract_original_variables(optima)
        bkd.assert_allclose(x_star, bkd.asarray([[0.5]]), atol=1e-5)
        worst = bkd.reshape(bkd.max(model(x_star)), (1, 1))
        bkd.assert_allclose(worst, bkd.asarray([[2.25]]), atol=1e-5)
        slack = minimax.get_minimax_value(optima) - worst
        assert bkd.to_bool(bkd.all(slack >= -1e-8))
        assert bkd.to_bool(bkd.all(slack <= 1e-2))

    def test_default_reaches_the_exact_avar_minimum(self, bkd: Backend[Array]) -> None:
        """No x on a fine grid has a smaller exact AVaR than x*, and the
        reported AVaR bounds the exact one from above to within the
        interior-point barrier offset.

        For n equally likely scenarios the exact AVaR is
        min_k f_k + sum_i max(f_i - f_k, 0) / (n (1 - alpha)): the
        Rockafellar-Uryasev objective is piecewise linear in t, so its
        minimum sits at one of the scenario values. The check uses only the
        model, so it holds whichever optimizer produced x*.
        """
        model = self._model(bkd)
        avar = AVaROptimizer(model, bkd.asarray([[-3.0, 3.0]]), alpha=0.5)
        optima = avar.minimize(bkd.zeros((1, 1))).optima()

        def exact_avar(xs: Array) -> Array:
            return self._exact_avar(bkd, model, xs, 0.5)

        x_star = avar.extract_original_variables(optima)
        at_star = exact_avar(x_star)
        offset = bkd.reshape(avar.get_avar_value(optima), (1,)) - at_star
        assert bkd.to_bool(bkd.all(offset >= -1e-8))
        assert bkd.to_bool(bkd.all(offset <= 1e-2))
        grid = bkd.reshape(bkd.linspace(-3.0, 3.0, 6001), (1, 6001))
        assert bkd.to_bool(bkd.all(at_star <= bkd.min(exact_avar(grid)) + 1e-6))

    def test_one_optimizer_serves_both(self, bkd: Backend[Array]) -> None:
        """One injected optimizer runs repeated minimax and AVaR solves."""
        from pyapprox.optimization.minimize.scipy.coordinates import (
            BackendCoordinates,
        )
        from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
            ScipyTrustConstr,
        )

        optimizer = ScipyTrustConstr(BackendCoordinates(bkd))
        model = self._model(bkd)
        bounds = bkd.asarray([[-3.0, 3.0]])
        for _ in range(2):
            shared = MinimaxOptimizer(model, bounds, optimizer=optimizer)
            assert shared.optimizer() is optimizer
            bkd.assert_allclose(
                shared.minimize().optima(),
                MinimaxOptimizer(model, bounds).minimize().optima(),
                rtol=1e-12,
            )
            shared_avar = AVaROptimizer(model, bounds, 0.5, optimizer=optimizer)
            bkd.assert_allclose(
                shared_avar.minimize().optima(),
                AVaROptimizer(model, bounds, 0.5).minimize().optima(),
                rtol=1e-12,
            )

    def test_refuses_a_non_optimizer(self, numpy_bkd: Backend[Array]) -> None:
        model = self._model(numpy_bkd)
        bounds = numpy_bkd.asarray([[-3.0, 3.0]])
        with pytest.raises(TypeError, match="RiskOptimizerProtocol"):
            MinimaxOptimizer(model, bounds, optimizer=object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="RiskOptimizerProtocol"):
            AVaROptimizer(model, bounds, 0.5, optimizer=object())  # type: ignore[arg-type]
