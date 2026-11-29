r"""Tests of the design state equation and its weights.

:math:`R(u;\, w) = (I_m \otimes M_1(w))\, u - \mathrm{vec}(C)` with
:math:`M_1(w) = \sum_k w_k (\phi_k \phi_k^\top + S_k)`, the
least-squares design matrices of 6 random points in 3 basis functions
plus random skew-symmetric :math:`S_k` (so a missing transpose shows,
while :math:`M_1(w)` stays invertible), at random weights in
:math:`[0.5, 1.5]`; :math:`C = I` (:math:`m = 3`) or a single column.

- Bilinearity: :math:`R + \mathrm{vec}(C)` is bilinear in :math:`(u, w)`,
  so :math:`R(a u_1 + b u_2; w) = a R(u_1; w) + b R(u_2; w) + (a + b - 1)
  \mathrm{vec}(C)` and the same in :math:`w` for fixed :math:`u`
  (:math:`a = 0.7`, :math:`b = -1.3`), to 1e-12.
- The constant Jacobian reproduces :math:`R(u) - R(0)`; the parameter
  Jacobian and the state-parameter second derivative (as the derivative
  of :math:`w \mapsto R_u(w)^\top \lambda`) pass central finite
  differences; every derivative passes the dot-product identity of its
  transpose. An affine map has no truncation error, so these checks
  bound the smallest relative error (below 1e-6) rather than the ratio.
- Solving :math:`R = 0` with ``Newton`` on ``KeepStateFree`` over
  ``BlockDiagonalLU`` gives :math:`M_1(w)^{-1} C` to 1e-12, with one
  factorization for the solve and every later request at the point.
- Through ``SteadyImplicitFunction`` with a misfit of observed entries
  of :math:`X`, the Jacobian and Hessian-vector product in :math:`w`
  pass ``DerivativeChecker`` (error ratio at most 1e-6). Wrong-model
  control: the state-parameter term without its transpose fails the
  Hessian check (error ratio above 1e-2).
- ``DesignWeights``: the version moves on every set, wrong shapes and an
  unset read are refused; ``DesignResidual`` refuses wrong arguments.
"""

from typing import Callable, Generic, Tuple

import numpy as np
import pytest

from pyapprox.expdesign.local.design_matrices.least_squares import (
    LeastSquaresDesignMatrices,
)
from pyapprox.expdesign.local.design_residual import DesignResidual, DesignWeights
from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.implicitfunction.observation_terms import (
    ObservationMisfit,
    StateEntries,
)
from pyapprox.implicitfunction.residual import ResidualProtocol
from pyapprox.implicitfunction.residual_derivatives import (
    DerivativeOperator,
    is_stated_zero,
)
from pyapprox.implicitfunction.setups import KeepStateFree
from pyapprox.implicitfunction.state_functional import StateFunctional
from pyapprox.implicitfunction.steady_function import (
    ParameterSetterProtocol,
    SteadyImplicitFunction,
)
from pyapprox.implicitfunction.steady_system import SteadySystem
from pyapprox.linalg.backend_block_diagonal import (
    BlockDiagonalFormat,
    BlockDiagonalLU,
)
from pyapprox.linalg.operators import LinearizationPoint
from pyapprox.linalg.rootfinding.nonlinear import Newton
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.linalg.counting_solver import CountingSolver

NWEIGHTS, NVARS = 6, 3


class _Problem(Generic[Array]):
    """The design matrices, the weights and the residual for one
    right-hand side."""

    def __init__(self, bkd: Backend[Array], rhs: str = "identity") -> None:
        rng = np.random.default_rng(7)
        self.bkd: Backend[Array] = bkd
        factors = bkd.asarray(rng.normal(size=(NWEIGHTS, NVARS)))
        # A skew-symmetric part makes every M_1(w) nonsymmetric, so a
        # missing transpose is detected, and keeps it invertible.
        skew = rng.normal(size=(NWEIGHTS, NVARS, NVARS))
        self.m1k = LeastSquaresDesignMatrices(factors, bkd).M1k() + bkd.asarray(
            0.3 * (skew - np.transpose(skew, (0, 2, 1)))
        )
        self.w = bkd.asarray(rng.uniform(0.5, 1.5, size=(NWEIGHTS, 1)))
        self.rhs = (
            bkd.eye(NVARS)
            if rhs == "identity"
            else bkd.asarray(rng.normal(size=(NVARS, 1)))
        )
        self.weights: DesignWeights[Array] = DesignWeights(bkd, NWEIGHTS)
        self.weights.set_param(self.w[:, 0])
        self.residual: DesignResidual[Array] = DesignResidual(
            self.weights, self.m1k, self.rhs
        )
        self.nstates = NVARS * self.residual.nrhs()
        self.rng = rng

    def random_state(self) -> Array:
        return self.bkd.asarray(self.rng.normal(size=(self.nstates, 1)))

    def m1(self, w: Array) -> Array:
        return self.bkd.einsum("k,kij->ij", w[:, 0], self.m1k)

    def at(self, w: Array, state: Array) -> Array:
        """:math:`R(u;\\, w)`, setting the weights."""
        self.weights.set_param(w[:, 0])
        return self.residual(state)


def _matrix(op: DerivativeOperator[Array], bkd: Backend[Array]) -> Array:
    """The matrix of ``op``, column by column from its action."""
    eye = bkd.eye(op.domain().size)
    return bkd.hstack([op.apply(eye[:, j : j + 1]) for j in range(op.domain().size)])


def _assert_dot_identity(
    op: DerivativeOperator[Array], bkd: Backend[Array], rng: np.random.Generator
) -> None:
    x = bkd.asarray(rng.normal(size=(op.domain().size, 2)))
    y = bkd.asarray(rng.normal(size=(op.range().size, 2)))
    lhs = bkd.sum(op.apply(x) * y, axis=0)
    rhs = bkd.sum(x * op.apply_transpose(y), axis=0)
    bkd.assert_allclose(lhs, rhs, rtol=1e-12)


def _min_fd_error(
    bkd: Backend[Array],
    nqoi: int,
    fun: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    sample: Array,
) -> float:
    errors = DerivativeChecker(
        FunctionWithJacobianFromCallable(
            nqoi=nqoi, nvars=sample.shape[0], fun=fun, jacobian=jacobian, bkd=bkd
        )
    ).check_derivatives(sample, relative=True, central=True)[0]
    return bkd.to_float(bkd.min(errors))


RHS = pytest.mark.parametrize("rhs", ["identity", "vector"])


class TestDesignResidual:
    @RHS
    def test_satisfies_protocols(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        assert isinstance(problem.residual, ResidualProtocol)
        assert isinstance(problem.weights, ParameterSetterProtocol)
        bundle = problem.residual.derivatives()
        assert bundle.jacobian is not None and bundle.jacobian.affine()
        assert is_stated_zero(bundle.state_state)
        assert is_stated_zero(bundle.param_param)
        assert bundle.state_param is not None and not is_stated_zero(bundle.state_param)

    @RHS
    def test_value_is_m1_x_minus_c(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        state = problem.random_state()
        x = problem.residual.state_matrix(state)
        expected = problem.residual.state_from_matrix(
            problem.m1(problem.w) @ x - problem.rhs
        )
        bkd.assert_allclose(problem.residual(state), expected, rtol=1e-12)
        # vec is the inverse of the matrix view.
        bkd.assert_allclose(problem.residual.state_from_matrix(x), state, rtol=0)

    @RHS
    def test_bilinearity(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        a, b = 0.7, -1.3
        vec_c = problem.residual.state_from_matrix(problem.rhs)
        u1, u2 = problem.random_state(), problem.random_state()
        w, w2 = problem.w, bkd.asarray(problem.rng.normal(size=(NWEIGHTS, 1)))
        in_state = problem.at(w, a * u1 + b * u2)
        bkd.assert_allclose(
            in_state,
            a * problem.at(w, u1) + b * problem.at(w, u2) + (a + b - 1.0) * vec_c,
            rtol=1e-12,
        )
        in_weights = problem.at(a * w + b * w2, u1)
        bkd.assert_allclose(
            in_weights,
            a * problem.at(w, u1) + b * problem.at(w2, u1) + (a + b - 1.0) * vec_c,
            rtol=1e-12,
        )

    @RHS
    def test_constant_jacobian(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        jacobian = problem.residual.derivatives().jacobian
        assert jacobian is not None
        state = problem.random_state()
        op = jacobian(state, LinearizationPoint(problem.residual.parameters_version()))
        assert isinstance(op.format(), BlockDiagonalFormat)
        zero = bkd.zeros((problem.nstates, 1))
        bkd.assert_allclose(
            op.apply(state),
            problem.residual(state) - problem.residual(zero),
            rtol=1e-12,
        )
        _assert_dot_identity(op, bkd, problem.rng)

    @RHS
    def test_parameter_jacobian(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        param = problem.residual.derivatives().param
        assert param is not None
        state = problem.random_state()
        op = param(state)
        _assert_dot_identity(op, bkd, problem.rng)

        def jacobian(w: Array) -> Array:
            problem.weights.set_param(w[:, 0])
            return _matrix(op, bkd)

        error = _min_fd_error(
            bkd, problem.nstates, lambda w: problem.at(w, state), jacobian, problem.w
        )
        assert error < 1e-6

    @RHS
    def test_state_parameter_second_derivative(
        self, bkd: Backend[Array], rhs: str
    ) -> None:
        r"""The derivative in :math:`w` of :math:`R_u(w)^\top \lambda`."""
        problem = _Problem(bkd, rhs)
        bundle = problem.residual.derivatives()
        jacobian, state_param = bundle.jacobian, bundle.state_param
        assert jacobian is not None and state_param is not None
        state, adj = problem.random_state(), problem.random_state()
        op = state_param(state, adj)
        _assert_dot_identity(op, bkd, problem.rng)

        def transposed_action(w: Array) -> Array:
            problem.weights.set_param(w[:, 0])
            point = LinearizationPoint(problem.residual.parameters_version())
            return jacobian(state, point).apply_transpose(adj)

        error = _min_fd_error(
            bkd,
            problem.nstates,
            transposed_action,
            lambda w: _matrix(op, bkd),
            problem.w,
        )
        assert error < 1e-6

    def test_refusals(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        with pytest.raises(TypeError, match="DesignWeightsSourceProtocol"):
            DesignResidual(3.0, problem.m1k, problem.rhs)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="design_matrices"):
            DesignResidual(problem.weights, problem.m1k[:5], problem.rhs)
        with pytest.raises(ValueError, match="design_matrices"):
            DesignResidual(problem.weights, problem.m1k[:, :2], problem.rhs)
        with pytest.raises(ValueError, match="rhs"):
            DesignResidual(problem.weights, problem.m1k, bkd.ones((2, 1)))
        with pytest.raises(ValueError, match="rhs"):
            DesignResidual(problem.weights, problem.m1k, bkd.ones((NVARS,)))
        with pytest.raises(ValueError, match="state"):
            problem.residual(bkd.ones((problem.nstates,)))
        with pytest.raises(ValueError, match="matrix"):
            problem.residual.state_from_matrix(bkd.ones((NVARS, 2)))


def _solve_system(
    problem: _Problem[Array],
) -> Tuple[Array, CountingSolver[Array, BlockDiagonalFormat[Array]]]:
    bkd = problem.bkd
    counting: CountingSolver[Array, BlockDiagonalFormat[Array]] = CountingSolver(
        BlockDiagonalLU(bkd)
    )
    system = SteadySystem(
        problem.residual, problem.residual.space(), KeepStateFree(counting)
    )
    newton: Newton[Array, Array] = Newton(atol=1e-13, rtol=0.0, maxiters=5)
    point = system.solve(newton, problem.residual.space().zeros(1))
    assert point.converged()
    point.jacobian_handle()
    point.jacobian_handle().transpose()
    return point.solution(), counting


class _UntransposedStateParam(DesignResidual[Array]):
    """The state-parameter term with :math:`M_{1,k}` in place of its
    transpose: a plausible wrong model."""

    def _state_param(self, state: Array, adj: Array) -> DerivativeOperator[Array]:
        return super()._param(adj)


def _error_ratios(
    problem: _Problem[Array], residual: DesignResidual[Array]
) -> list[float]:
    """The Jacobian and HVP error ratios of a misfit of observed entries
    of X as a function of the weights."""
    bkd, nstates = problem.bkd, problem.nstates
    misfit = ObservationMisfit(
        bkd, StateEntries(bkd, nstates, [0, nstates - 1]), bkd.asarray([[0.3], [-0.2]])
    )
    functional: StateFunctional[Array, Array] = StateFunctional.from_terms(
        bkd, 1, state_terms=(misfit,)
    )
    function: SteadyImplicitFunction[Array, BlockDiagonalFormat[Array]] = (
        SteadyImplicitFunction(
            residual,
            residual.space(),
            problem.weights,
            KeepStateFree(BlockDiagonalLU(bkd)),
            Newton(atol=1e-13, rtol=0.0, maxiters=5),
            functional,
            residual.space().zeros(1),
            bkd,
        )
    )
    derivs = function.derivatives()
    assert derivs.jacobian is not None and derivs.hvp is not None
    checker = DerivativeChecker(function)
    errors = checker.check_derivatives(problem.w, relative=True, central=True)
    return [bkd.to_float(checker.error_ratio(error)) for error in errors]


class TestDesignSolve:
    @RHS
    def test_solution_is_m1_inverse_c(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        state, counting = _solve_system(problem)
        bkd.assert_allclose(
            problem.residual.state_matrix(state),
            bkd.solve(problem.m1(problem.w), problem.rhs),
            rtol=1e-12,
        )
        # One factorization serves the solve and every request at the point.
        assert counting.setups == 1

    @RHS
    def test_criterion_derivatives_through_the_engine(
        self, bkd: Backend[Array], rhs: str
    ) -> None:
        """A misfit of observed entries of X as a function of the weights:
        exercises the parameter Jacobian (gradient) and the
        state-parameter second derivative (HVP)."""
        problem = _Problem(bkd, rhs)
        ratios = _error_ratios(problem, problem.residual)
        assert len(ratios) == 2
        assert max(ratios) <= 1e-6

    @RHS
    def test_wrong_model_control(self, bkd: Backend[Array], rhs: str) -> None:
        problem = _Problem(bkd, rhs)
        wrong: _UntransposedStateParam[Array] = _UntransposedStateParam(
            problem.weights, problem.m1k, problem.rhs
        )
        jacobian_ratio, hvp_ratio = _error_ratios(problem, wrong)
        assert jacobian_ratio <= 1e-6
        assert hvp_ratio > 1e-2


class TestDesignWeights:
    def test_version_moves_on_every_set(self, bkd: Backend[Array]) -> None:
        weights: DesignWeights[Array] = DesignWeights(bkd, 3)
        assert weights.parameters_version() == 0
        w = bkd.asarray([0.2, 0.3, 0.5])
        weights.set_param(w)
        assert weights.parameters_version() == 1
        weights.set_param(w)
        assert weights.parameters_version() == 2
        bkd.assert_allclose(weights.weights(), bkd.reshape(w, (3, 1)), rtol=0)
        assert weights.nparams() == 3

    def test_the_residual_reports_the_weights_version(
        self, bkd: Backend[Array]
    ) -> None:
        problem = _Problem(bkd)
        before = problem.residual.parameters_version()
        problem.weights.set_param(problem.w[:, 0])
        assert problem.residual.parameters_version() == before + 1

    def test_refusals(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="positive"):
            DesignWeights(bkd, 0)
        weights: DesignWeights[Array] = DesignWeights(bkd, 3)
        with pytest.raises(RuntimeError, match="set_param"):
            weights.weights()
        for shape in [(3, 1), (2,), (1, 3)]:
            with pytest.raises(ValueError, match="shape"):
                weights.set_param(bkd.ones(shape))
        assert weights.parameters_version() == 0
