r"""Tests of the column quadratic forms of a design state.

:math:`Q_j(u;\, w) = x_j^\top M_0(w)\, x_j` for the columns :math:`x_j`
of :math:`X`, :math:`u = \mathrm{vec}(X)`, with 6 candidate points in 3
basis functions, at random weights in :math:`[0.5, 1.5]`.

- Term level, with :math:`M_{0,k}` the heteroscedastic least-squares
  matrices plus random skew-symmetric parts (so a missing transpose
  shows), :math:`m = 3`, a random state and random value weights: the
  value is :math:`\mathrm{diag}(X^\top M_0 X)`; ``wrt_state`` and
  ``wrt_param`` are the derivatives of the value, and ``state_state``,
  ``state_param``, ``param_state`` the derivatives of
  :math:`(\partial Q/\partial u)^\top \omega` and :math:`(\partial
  Q/\partial w)^\top \omega`, by central finite differences (smallest
  relative error below 1e-6: the maps are linear or quadratic, so there
  is no truncation error to give a ratio); :math:`(\partial Q/\partial
  w)^\top \omega` does not change with :math:`w` (``param_param`` zero).
  Both linearizations pass the dot-product identity, ``state_state`` is
  symmetric and ``param_state`` is the transpose of ``state_param``, to
  1e-12.
- ``Summed``: the mapped term's value, first derivatives (both
  directions) and second derivatives equal the unsummed term's rows
  summed, and its weights repeated, to 1e-12.
- Through the engine, with the symmetric heteroscedastic matrices and
  :math:`C = I`: ``SteadyImplicitFunction`` of ``DesignResidual`` and the
  summed forms gives :math:`\mathrm{tr}(M_1^{-1} M_0 M_1^{-1})` to 1e-12
  (A-optimal), and with :math:`C = c` gives :math:`c^\top M_1^{-1} M_0
  M_1^{-1} c` (C-optimal); its Jacobian and Hessian-vector product pass
  ``DerivativeChecker`` (error ratio at most 1e-6).
- Refusals of wrong arguments.
"""

from typing import Callable, Generic

import numpy as np
import pytest

from pyapprox.expdesign.local.column_quadratic_forms import ColumnQuadraticForms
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
from pyapprox.implicitfunction.functional_terms import (
    LinearizationProtocol,
    StateCurvatureFn,
    StateTermProtocol,
)
from pyapprox.implicitfunction.mapped_terms import MappedStateTerm, Summed
from pyapprox.implicitfunction.setups import KeepStateFree
from pyapprox.implicitfunction.state_functional import StateFunctional
from pyapprox.implicitfunction.steady_function import SteadyImplicitFunction
from pyapprox.linalg.backend_block_diagonal import (
    BlockDiagonalFormat,
    BlockDiagonalLU,
)
from pyapprox.linalg.rootfinding.nonlinear import Newton
from pyapprox.util.backends.protocols import Array, Backend

NWEIGHTS, NVARS = 6, 3


class _Problem(Generic[Array]):
    """The design matrices, the weights and the forms for ``nrhs``
    columns; ``skew`` adds skew-symmetric parts to every matrix."""

    def __init__(self, bkd: Backend[Array], nrhs: int = 3, skew: bool = True) -> None:
        rng = np.random.default_rng(11)
        self.bkd: Backend[Array] = bkd
        factors = bkd.asarray(rng.normal(size=(NWEIGHTS, NVARS)))
        noise = bkd.asarray(rng.uniform(0.5, 1.5, size=(NWEIGHTS,)))
        matrices = LeastSquaresDesignMatrices(factors, bkd, noise)
        self.m0k, self.m1k = matrices.M0k(), matrices.M1k()
        if skew:
            parts = rng.normal(size=(2, NWEIGHTS, NVARS, NVARS))
            parts = 0.3 * (parts - np.transpose(parts, (0, 1, 3, 2)))
            self.m0k = self.m0k + bkd.asarray(parts[0])
            self.m1k = self.m1k + bkd.asarray(parts[1])
        self.w = bkd.asarray(rng.uniform(0.5, 1.5, size=(NWEIGHTS, 1)))
        self.weights: DesignWeights[Array] = DesignWeights(bkd, NWEIGHTS)
        self.weights.set_param(self.w[:, 0])
        self.nrhs = nrhs
        self.nstates = NVARS * nrhs
        self.forms: ColumnQuadraticForms[Array] = ColumnQuadraticForms(
            self.weights, self.m0k, nrhs
        )
        self.rng = rng

    def column(self, nrows: int) -> Array:
        return self.bkd.asarray(self.rng.normal(size=(nrows, 1)))

    def m(self, matrices: Array, w: Array) -> Array:
        return self.bkd.einsum("k,kij->ij", w[:, 0], matrices)

    def set(self, w: Array) -> None:
        self.weights.set_param(w[:, 0])


def _first(
    term: StateTermProtocol[Array, Array],
) -> tuple[
    Callable[[Array], LinearizationProtocol[Array, Array]],
    Callable[[Array], LinearizationProtocol[Array, Array]],
]:
    bundle = term.derivatives()
    wrt_state, wrt_param = bundle.wrt_state, bundle.wrt_param
    assert wrt_state is not None and wrt_param is not None

    def by_param(state: Array) -> LinearizationProtocol[Array, Array]:
        linearization = wrt_param(state)
        assert linearization is not None
        return linearization

    return wrt_state, by_param


def _second(
    term: StateTermProtocol[Array, Array],
) -> tuple[
    StateCurvatureFn[Array, Array],
    StateCurvatureFn[Array, Array],
    StateCurvatureFn[Array, Array],
    StateCurvatureFn[Array, Array],
]:
    bundle = term.derivatives()
    fields = (
        bundle.state_state,
        bundle.state_param,
        bundle.param_state,
        bundle.param_param,
    )
    state_state, state_param, param_state, param_param = fields
    assert state_state is not None and state_param is not None
    assert param_state is not None and param_param is not None
    return state_state, state_param, param_state, param_param


def _columns_of(
    bkd: Backend[Array], apply: Callable[[Array], Array], ncols: int
) -> Array:
    """The matrix of a linear ``apply``, column by column."""
    eye = bkd.eye(ncols)
    return bkd.hstack([apply(eye[:, j : j + 1]) for j in range(ncols)])


def _curvature(
    field: StateCurvatureFn[Array, Array], state: Array, weights: Array
) -> Callable[[Array], Array]:
    def apply(x: Array) -> Array:
        result = field(state, weights, x)
        assert result is not None
        return result

    return apply


def _min_fd_error(
    bkd: Backend[Array],
    fun: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    sample: Array,
) -> float:
    nqoi = fun(sample).shape[0]
    errors = DerivativeChecker(
        FunctionWithJacobianFromCallable(
            nqoi=nqoi, nvars=sample.shape[0], fun=fun, jacobian=jacobian, bkd=bkd
        )
    ).check_derivatives(sample, relative=True, central=True)[0]
    return bkd.to_float(bkd.min(errors))


def _inner(bkd: Backend[Array], x: Array, y: Array) -> Array:
    return bkd.reshape(bkd.sum(x * y), (1,))


class TestColumnQuadraticForms:
    def test_value(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        assert isinstance(problem.forms, StateTermProtocol)
        assert problem.forms.nqoi() == 3
        state = problem.column(problem.nstates)
        x = bkd.transpose(bkd.reshape(state, (3, NVARS)))
        expected = bkd.reshape(
            bkd.diag(x.T @ problem.m(problem.m0k, problem.w) @ x), (3, 1)
        )
        bkd.assert_allclose(problem.forms.value(state), expected, rtol=1e-12)

    def test_first_derivatives(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        forms, nstates = problem.forms, problem.nstates
        wrt_state, wrt_param = _first(forms)
        state = problem.column(nstates)
        omega = problem.column(3)
        for linearization, size in [
            (wrt_state(state), nstates),
            (wrt_param(state), NWEIGHTS),
        ]:
            x = problem.column(size)
            bkd.assert_allclose(
                _inner(bkd, linearization.apply(x), omega),
                _inner(bkd, x, linearization.apply_transpose(omega)),
                rtol=1e-12,
            )
        assert (
            _min_fd_error(
                bkd,
                forms.value,
                lambda u: _columns_of(bkd, wrt_state(u).apply, nstates),
                state,
            )
            < 1e-6
        )

        def value_in_weights(w: Array) -> Array:
            problem.set(w)
            return forms.value(state)

        def jacobian_in_weights(w: Array) -> Array:
            problem.set(w)
            return _columns_of(bkd, wrt_param(state).apply, NWEIGHTS)

        error = _min_fd_error(bkd, value_in_weights, jacobian_in_weights, problem.w)
        assert error < 1e-6

    def test_second_derivatives(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        forms, nstates = problem.forms, problem.nstates
        wrt_state, wrt_param = _first(forms)
        state_state, state_param, param_state, param_param = _second(forms)
        state, omega = problem.column(nstates), problem.column(3)

        def state_gradient(u: Array) -> Array:
            return wrt_state(u).apply_transpose(omega)

        def param_gradient(u: Array) -> Array:
            return wrt_param(u).apply_transpose(omega)

        def state_gradient_in_weights(w: Array) -> Array:
            problem.set(w)
            return wrt_state(state).apply_transpose(omega)

        def state_param_matrix(w: Array) -> Array:
            problem.set(w)
            return _columns_of(bkd, _curvature(state_param, state, omega), NWEIGHTS)

        checks = [
            (
                state_gradient,
                lambda u: _columns_of(bkd, _curvature(state_state, u, omega), nstates),
                state,
            ),
            (
                param_gradient,
                lambda u: _columns_of(bkd, _curvature(param_state, u, omega), nstates),
                state,
            ),
            (state_gradient_in_weights, state_param_matrix, problem.w),
        ]
        for fun, jacobian, sample in checks:
            assert _min_fd_error(bkd, fun, jacobian, sample) < 1e-6
        # Q is linear in w: its weight gradient does not move with w.
        problem.set(problem.w)
        before = param_gradient(state)
        problem.set(problem.w + problem.column(NWEIGHTS))
        bkd.assert_allclose(param_gradient(state), before, rtol=1e-12)
        assert param_param(state, omega, problem.column(NWEIGHTS)) is None

    def test_second_derivative_symmetry(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        state_state, state_param, param_state, _ = _second(problem.forms)
        nstates = problem.nstates
        state, omega = problem.column(nstates), problem.column(3)
        x, y = problem.column(nstates), problem.column(nstates)
        v = problem.column(NWEIGHTS)
        hx, hy = state_state(state, omega, x), state_state(state, omega, y)
        sv, py = state_param(state, omega, v), param_state(state, omega, y)
        assert hx is not None and hy is not None
        assert sv is not None and py is not None
        bkd.assert_allclose(_inner(bkd, y, hx), _inner(bkd, x, hy), rtol=1e-12)
        bkd.assert_allclose(_inner(bkd, y, sv), _inner(bkd, v, py), rtol=1e-12)

    def test_refusals(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        with pytest.raises(TypeError, match="ColumnFormWeightsProtocol"):
            ColumnQuadraticForms(3.0, problem.m0k, 3)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="design_matrices"):
            ColumnQuadraticForms(problem.weights, problem.m0k[:5], 3)
        with pytest.raises(ValueError, match="design_matrices"):
            ColumnQuadraticForms(problem.weights, problem.m0k[:, :2], 3)
        with pytest.raises(ValueError, match="nrhs"):
            ColumnQuadraticForms(problem.weights, problem.m0k, 0)
        with pytest.raises(ValueError, match="state"):
            problem.forms.value(bkd.ones((problem.nstates,)))


class TestSummedForms:
    def test_summed_is_the_sum_of_the_rows(self, bkd: Backend[Array]) -> None:
        problem = _Problem(bkd)
        forms, nstates = problem.forms, problem.nstates
        summed: MappedStateTerm[Array, Array] = MappedStateTerm(forms, Summed(bkd, 3))
        assert summed.nqoi() == 1
        state = problem.column(nstates)
        omega = problem.column(1)
        repeated = bkd.ones((3, 1)) * omega
        bkd.assert_allclose(
            summed.value(state),
            bkd.sum(forms.value(state), axis=0, keepdims=True),
            rtol=1e-12,
        )
        inner_first, outer_first = _first(forms), _first(summed)
        for inner, outer, size in zip(inner_first, outer_first, [nstates, NWEIGHTS]):
            x = problem.column(size)
            bkd.assert_allclose(
                outer(state).apply(x),
                bkd.sum(inner(state).apply(x), axis=0, keepdims=True),
                rtol=1e-12,
            )
            bkd.assert_allclose(
                outer(state).apply_transpose(omega),
                inner(state).apply_transpose(repeated),
                rtol=1e-12,
            )
        sizes = [nstates, NWEIGHTS, nstates]
        pairs = zip(_second(forms)[:3], _second(summed)[:3], sizes)
        for inner_field, outer_field, size in pairs:
            x = problem.column(size)
            expected = inner_field(state, repeated, x)
            actual = outer_field(state, omega, x)
            assert expected is not None and actual is not None
            bkd.assert_allclose(actual, expected, rtol=1e-12)
        assert _second(summed)[3](state, omega, problem.column(NWEIGHTS)) is None


def _criterion(
    problem: _Problem[Array], rhs: Array
) -> SteadyImplicitFunction[Array, BlockDiagonalFormat[Array]]:
    """The summed column forms of :math:`X = M_1(w)^{-1} C` as a function
    of the weights."""
    bkd = problem.bkd
    residual: DesignResidual[Array] = DesignResidual(problem.weights, problem.m1k, rhs)
    forms: ColumnQuadraticForms[Array] = ColumnQuadraticForms(
        problem.weights, problem.m0k, residual.nrhs()
    )
    summed: MappedStateTerm[Array, Array] = MappedStateTerm(
        forms, Summed(bkd, residual.nrhs())
    )
    functional: StateFunctional[Array, Array] = StateFunctional.from_terms(
        bkd, 1, state_terms=(summed,)
    )
    return SteadyImplicitFunction(
        residual,
        residual.space(),
        problem.weights,
        KeepStateFree(BlockDiagonalLU(bkd)),
        Newton(atol=1e-13, rtol=0.0, maxiters=5),
        functional,
        residual.space().zeros(1),
        bkd,
    )


class TestThroughTheEngine:
    @pytest.mark.parametrize("rhs", ["identity", "vector"])
    def test_a_and_c_optimal_values_and_derivatives(
        self, bkd: Backend[Array], rhs: str
    ) -> None:
        problem = _Problem(bkd, skew=False)
        c = bkd.eye(NVARS) if rhs == "identity" else problem.column(NVARS)
        function = _criterion(problem, c)
        m1, m0 = problem.m(problem.m1k, problem.w), problem.m(problem.m0k, problem.w)
        x = bkd.solve(m1, c)
        # tr(M1^{-1} M0 M1^{-1}) for C = I, c^T M1^{-1} M0 M1^{-1} c for C = c.
        expected = bkd.reshape(bkd.sum(bkd.diag(x.T @ m0 @ x)), (1, 1))
        bkd.assert_allclose(function(problem.w), expected, rtol=1e-12)
        derivs = function.derivatives()
        assert derivs.jacobian is not None and derivs.hvp is not None
        checker = DerivativeChecker(function)
        errors = checker.check_derivatives(problem.w, relative=True, central=True)
        assert len(errors) == 2
        for error in errors:
            assert bkd.to_float(checker.error_ratio(error)) <= 1e-6
