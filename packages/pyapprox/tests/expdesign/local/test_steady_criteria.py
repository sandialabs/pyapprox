r"""Tests of the A-, C-, I-, G- and R-optimal criteria on the steady engine.

Least-squares design matrices with heteroscedastic noise (10 candidate
points, 4 basis functions, noise multipliers in :math:`[0.5, 1.5]`), 6
prediction points, random weights on the simplex, :math:`c = (1, -0.5,
2, 0.3)`, uniform prediction weights for I-optimality:

- Values, Jacobians and Hessian-vector products equal a dense reference
  (``bkd.solve`` of :math:`M_1` against :math:`C`, the adjoint gradient
  and second-order formulas written out per column), summed (A, C, I) or
  per column (G, R), to 1e-12.
- Homoscedastic A equals :math:`\mathrm{tr}(M_1^{-1})`, and I with
  custom prediction weights :math:`p` equals :math:`\mathrm{tr}(M_1^{-1}
  M_0 M_1^{-1} \Phi^\top \mathrm{diag}(p) \Phi)`, to 1e-12.
- Values equal the closed forms to 1e-12: A :math:`\mathrm{tr}(M_1^{-1}
  M_0 M_1^{-1})`, C :math:`c^\top M_1^{-1} M_0 M_1^{-1} c`, I
  :math:`\mathrm{tr}(M_1^{-1} M_0 M_1^{-1} B)` with :math:`B =
  \Phi^\top \mathrm{diag}(p) \Phi`, G and R :math:`\mathrm{diag}(\Phi
  M_1^{-1} M_0 M_1^{-1} \Phi^\top)`.
- ``DerivativeChecker`` passes on the Jacobian and the HVP (G and R: the
  weighted HVP with random weights), error ratio at most 1e-6.
- On ``torch_bkd``, autograd of the value equals the adjoint Jacobian to
  1e-10: the weights reach the solve through the graph.
- Evaluating at :math:`w_1, w_2, w_1` gives each one's own value and
  Jacobian to 1e-12, nothing carried from the previous call.
- With a counting solver: one factorization per point for its gradient
  and HVP, and one per criterion call (value, Jacobian, HVP).
- Every criterion satisfies ``LocalOEDCriterionProtocol``; G and R have
  no ``hvp`` method and a weighted HVP in their bundle.
"""

from typing import Callable, Generic, List, Optional, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

from pyapprox.expdesign.local.criteria.a_optimal import AOptimalCriterion
from pyapprox.expdesign.local.criteria.c_optimal import COptimalCriterion
from pyapprox.expdesign.local.criteria.g_optimal import GOptimalCriterion
from pyapprox.expdesign.local.criteria.i_optimal import IOptimalCriterion
from pyapprox.expdesign.local.criteria.r_optimal import ROptimalCriterion
from pyapprox.expdesign.local.criteria.steady_criterion import (
    SteadyDesignCriterion,
)
from pyapprox.expdesign.local.design_matrices.least_squares import (
    LeastSquaresDesignMatrices,
)
from pyapprox.expdesign.local.protocols.criterion import (
    LocalOEDCriterionProtocol,
)
from pyapprox.expdesign.local.solver.avar_solver import AVaRLocalOEDSolver
from pyapprox.expdesign.local.solver.minimax_solver import MinimaxLocalOEDSolver
from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.linalg.backend_block_diagonal import (
    BlockDiagonalFormat,
    BlockDiagonalLU,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.linalg.counting_solver import CountingSolver

NPTS, NVARS, NPRED = 10, 4, 6
NAMES = ["A", "C", "I", "G", "R"]
SCALAR = ["A", "C", "I"]


class _Data(Generic[Array]):
    """The design matrices, prediction factors and weights, on one
    backend."""

    def __init__(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(42)
        self.bkd: Backend[Array] = bkd
        self.factors = bkd.asarray(rng.normal(size=(NPTS, NVARS)))
        self.noise = bkd.asarray(rng.uniform(0.5, 1.5, size=(NPTS,)))
        self.pred = bkd.asarray(rng.normal(size=(NPRED, NVARS)))
        self.c = bkd.asarray([1.0, -0.5, 2.0, 0.3])
        self.weights = [self._simplex(rng) for _ in range(2)]
        self.rng = rng

    @staticmethod
    def _simplex(rng: np.random.Generator) -> NDArray[np.float64]:
        raw: NDArray[np.float64] = rng.uniform(0.2, 1.0, size=(NPTS, 1))
        simplex: NDArray[np.float64] = raw / raw.sum()
        return simplex

    def w(self, index: int = 0) -> Array:
        return self.bkd.asarray(self.weights[index])

    def matrices(self) -> LeastSquaresDesignMatrices[Array]:
        return LeastSquaresDesignMatrices(self.factors, self.bkd, self.noise)

    def criterion(
        self,
        name: str,
        solver: Optional[CountingSolver[Array, BlockDiagonalFormat[Array]]] = None,
    ) -> SteadyDesignCriterion[Array]:
        dm, bkd = self.matrices(), self.bkd
        if name == "A":
            return AOptimalCriterion(dm, bkd, solver)
        if name == "C":
            return COptimalCriterion(dm, self.c, bkd, solver)
        if name == "I":
            return IOptimalCriterion(dm, self.pred, bkd, solver=solver)
        if name == "G":
            return GOptimalCriterion(dm, self.pred, bkd, solver)
        return ROptimalCriterion(dm, self.pred, bkd, solver)

    def rhs(self, name: str) -> Array:
        """The right-hand side C of the criterion, ``(NVARS, m)``."""
        bkd = self.bkd
        if name == "A":
            return bkd.eye(NVARS)
        if name == "C":
            return bkd.reshape(self.c, (NVARS, 1))
        if name == "I":
            weights = bkd.full((NPRED,), 1.0 / NPRED)
            return bkd.cholesky(self.pred.T @ (weights[:, None] * self.pred))
        return self.pred.T

    def dense_reference(
        self, name: str, w: Array, v: Array
    ) -> Tuple[Array, Array, Array]:
        r"""Per column :math:`j` of :math:`X = M_1^{-1} C`, by dense solves:
        the values :math:`q_j = x_j^\top M_0 x_j` ``(m, 1)``, the
        Jacobian ``(m, NPTS)`` and the HVPs along ``v`` ``(NPTS, m)``.
        Summed over the columns for the scalar criteria.

        With symmetric :math:`M_{0,k}, M_{1,k}` (least squares) and
        :math:`\lambda_j = 2 M_1^{-1} M_0 x_j`:
        :math:`\partial q_j/\partial w_k = x_j^\top M_{0,k} x_j -
        \lambda_j^\top M_{1,k} x_j`. Along :math:`v`,
        :math:`\dot x_j = -M_1^{-1} M_1(v) x_j`, :math:`\dot\lambda_j =
        M_1^{-1}(2 M_0(v) x_j + 2 M_0 \dot x_j - M_1(v) \lambda_j)`, and
        the HVP is :math:`2 \dot x_j^\top M_{0,k} x_j - \dot\lambda_j^\top
        M_{1,k} x_j - \lambda_j^\top M_{1,k} \dot x_j`."""
        bkd, dm = self.bkd, self.matrices()
        m0k, m1k = dm.M0k(), dm.M1k()
        m0, m1 = dm.M0(w), dm.M1(w)
        m0v = bkd.einsum("k,kab->ab", v[:, 0], m0k)
        m1v = bkd.einsum("k,kab->ab", v[:, 0], m1k)
        x = bkd.solve(m1, self.rhs(name))
        lam = bkd.solve(m1, 2.0 * m0 @ x)
        dx = -bkd.solve(m1, m1v @ x)
        dlam = bkd.solve(m1, 2.0 * m0v @ x + 2.0 * m0 @ dx - m1v @ lam)

        def forms(left: Array, mats: Array, right: Array) -> Array:
            """``(k, j)`` entries ``left_j^T mats_k right_j``."""
            return bkd.einsum("aj,kab,bj->kj", left, mats, right)

        values = bkd.einsum("aj,ab,bj->j", x, m0, x)[:, None]
        jacobian = (forms(x, m0k, x) - forms(lam, m1k, x)).T
        hvps = 2.0 * forms(dx, m0k, x) - forms(dlam, m1k, x) - forms(lam, m1k, dx)
        if name in SCALAR:
            return (
                bkd.sum(values, axis=0, keepdims=True),
                bkd.sum(jacobian, axis=0, keepdims=True),
                bkd.sum(hvps, axis=1, keepdims=True),
            )
        return values, jacobian, hvps

    def closed_form(self, name: str, w: Array) -> Array:
        bkd, dm = self.bkd, self.matrices()
        m1inv = bkd.inv(dm.M1(w))
        cov = m1inv @ dm.M0(w) @ m1inv
        if name == "A":
            return bkd.reshape(bkd.trace(cov), (1, 1))
        if name == "C":
            return bkd.reshape(self.c @ cov @ self.c, (1, 1))
        if name == "I":
            b = self.pred.T @ self.pred / NPRED
            return bkd.reshape(bkd.trace(cov @ b), (1, 1))
        return bkd.reshape(bkd.diag(self.pred @ cov @ self.pred.T), (NPRED, 1))


ALL = pytest.mark.parametrize("name", NAMES)


class TestSteadyCriteria:
    @ALL
    def test_protocol(self, bkd: Backend[Array], name: str) -> None:
        crit = _Data(bkd).criterion(name)
        assert isinstance(crit, LocalOEDCriterionProtocol)
        assert crit.nvars() == NPTS and crit.ndesign_vars() == NVARS
        assert crit.nqoi() == (1 if name in SCALAR else NPRED)
        derivs = crit.derivatives()
        assert derivs.jacobian is not None and derivs.whvp is not None
        if name in SCALAR:
            assert derivs.hvp is not None and hasattr(crit, "hvp")
        else:
            assert derivs.hvp is None and not hasattr(crit, "hvp")

    @ALL
    def test_matches_the_dense_reference(self, bkd: Backend[Array], name: str) -> None:
        data = _Data(bkd)
        crit = data.criterion(name)
        w = data.w()
        v = bkd.asarray(data.rng.normal(size=(NPTS, 1)))
        value, jacobian, hvp = data.dense_reference(name, w, v)
        bkd.assert_allclose(crit(w), value, rtol=1e-12)
        # Entries far below the largest are differences of large terms:
        # compare them on the largest entry's scale.
        scale = 1e-12 * bkd.to_float(bkd.max(bkd.abs(jacobian)))
        bkd.assert_allclose(crit.jacobian(w), jacobian, rtol=1e-12, atol=scale)
        whvp = crit.derivatives().whvp
        assert whvp is not None
        if name in SCALAR:
            bkd.assert_allclose(whvp(w, v, bkd.ones((1, 1))), hvp, rtol=1e-12)
        else:
            # The weighted HVP of the rows, each row's HVP weighted.
            omega = bkd.asarray(data.rng.normal(size=(NPRED, 1)))
            bkd.assert_allclose(whvp(w, v, omega), hvp @ omega, rtol=1e-12)

    @ALL
    def test_closed_form(self, bkd: Backend[Array], name: str) -> None:
        data = _Data(bkd)
        w = data.w()
        bkd.assert_allclose(
            data.criterion(name)(w), data.closed_form(name, w), rtol=1e-12
        )

    def test_homoscedastic_a_is_the_trace_of_the_inverse(
        self, bkd: Backend[Array]
    ) -> None:
        data = _Data(bkd)
        dm: LeastSquaresDesignMatrices[Array] = LeastSquaresDesignMatrices(
            data.factors, bkd
        )
        w = data.w()
        expected = bkd.reshape(bkd.trace(bkd.inv(dm.M1(w))), (1, 1))
        bkd.assert_allclose(AOptimalCriterion(dm, bkd)(w), expected, rtol=1e-12)

    def test_i_with_prediction_weights(self, bkd: Backend[Array]) -> None:
        data = _Data(bkd)
        raw = bkd.asarray(data.rng.uniform(0.2, 1.0, size=(NPRED,)))
        p = raw / bkd.sum(raw)
        dm = data.matrices()
        w = data.w()
        crit: IOptimalCriterion[Array] = IOptimalCriterion(
            dm, data.pred, bkd, pred_weights=p
        )
        m1inv = bkd.inv(dm.M1(w))
        b = data.pred.T @ (p[:, None] * data.pred)
        expected = bkd.trace(m1inv @ dm.M0(w) @ m1inv @ b)
        bkd.assert_allclose(crit(w), bkd.reshape(expected, (1, 1)), rtol=1e-12)

    @ALL
    def test_derivative_checker(self, bkd: Backend[Array], name: str) -> None:
        data = _Data(bkd)
        crit = data.criterion(name)
        weights = (
            None
            if name in SCALAR
            else bkd.asarray(data.rng.uniform(0.5, 1.5, size=(NPRED, 1)))
        )
        checker = DerivativeChecker(crit)
        errors = checker.check_derivatives(
            data.w(), relative=True, central=True, weights=weights
        )
        assert len(errors) == 2
        for error in errors:
            assert bkd.to_float(checker.error_ratio(error)) <= 1e-6

    @pytest.mark.parametrize("name", ["A", "G"])
    def test_autograd_of_the_value(
        self, torch_bkd: AutodiffBackend[Array], name: str
    ) -> None:
        bkd = torch_bkd
        data = _Data(bkd)
        crit = data.criterion(name)
        w = data.w()

        def value(flat: Array) -> Array:
            return crit(bkd.reshape(flat, (NPTS, 1)))[:, 0]

        bkd.assert_allclose(bkd.jacobian(value, w[:, 0]), crit.jacobian(w), rtol=1e-10)

    @ALL
    def test_interleaved_weights(self, bkd: Backend[Array], name: str) -> None:
        data = _Data(bkd)
        crit = data.criterion(name)
        w1, w2 = data.w(0), data.w(1)
        first = (crit(w1), crit.jacobian(w1))
        second = (crit(w2), crit.jacobian(w2))
        again = (crit(w1), crit.jacobian(w1))
        for index, expected in [(0, first), (1, second), (0, again)]:
            fresh = data.criterion(name)
            w = data.w(index)
            bkd.assert_allclose(expected[0], fresh(w), rtol=1e-12)
            bkd.assert_allclose(expected[1], fresh.jacobian(w), rtol=1e-12)
        bkd.assert_allclose(data.closed_form(name, w2), second[0], rtol=1e-12)

    @pytest.mark.parametrize("name", SCALAR)
    def test_one_factorization_per_point(self, bkd: Backend[Array], name: str) -> None:
        data = _Data(bkd)
        counting: CountingSolver[Array, BlockDiagonalFormat[Array]] = CountingSolver(
            BlockDiagonalLU(bkd)
        )
        crit = data.criterion(name, counting)
        w = data.w()
        v = bkd.asarray(data.rng.normal(size=(NPTS, 1)))
        point = crit.implicit_map().point(w)
        point.gradient(None)
        point.hvp(v, None)
        point.tangent(v)
        assert counting.setups == 1
        calls: List[Callable[[], Array]] = [
            lambda: crit(w),
            lambda: crit.jacobian(w),
        ]
        hvp = crit.derivatives().hvp
        assert hvp is not None
        calls.append(lambda: hvp(w, v))
        for ncalls, call in enumerate(calls, start=2):
            call()
            assert counting.setups == ncalls

    def test_r_and_g_rows_match_for_the_same_prediction_points(
        self, bkd: Backend[Array]
    ) -> None:
        """``ROptimalCriterion`` and ``GOptimalCriterion`` return the same
        per-point prediction variances (and Jacobians) for the same design
        matrices and prediction factors. Their designs differ because the
        solvers apply different risk measures to these rows: the maximum
        (minimax) and AVaR at level alpha. With ``npred`` equally weighted
        prediction points AVaR_alpha of the rows equals their maximum iff
        alpha >= 1 - 1/npred, so only then do the R- and G-optimal designs
        coincide."""
        data = _Data(bkd)
        g, r = data.criterion("G"), data.criterion("R")
        w = data.w()
        bkd.assert_allclose(r(w), g(w), rtol=1e-12)
        bkd.assert_allclose(r.jacobian(w), g.jacobian(w), rtol=1e-12)

    def test_refusals(self, bkd: Backend[Array]) -> None:
        data = _Data(bkd)
        with pytest.raises(TypeError, match="DesignMatricesProtocol"):
            AOptimalCriterion(3.0, bkd)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="vec"):
            COptimalCriterion(data.matrices(), bkd.ones((NVARS, 1)), bkd)
        with pytest.raises(ValueError, match="samples shape"):
            data.criterion("A")(bkd.ones((NPTS,)))


class TestRiskMeasuresOfTheRows:
    """The R-optimal design (AVaR at alpha of the rows) is the G-optimal
    one (their maximum) when alpha = 1 - 1/npred, and not for alpha = 0
    (their mean): 7 candidate points, 3 basis functions, 4 prediction
    points, homoscedastic least squares; designs are compared through the
    largest prediction variance they reach, which is unique where the
    optimal weights may not be (relative 1e-5 equal, and more than 1e-3
    apart)."""

    def test_avar_at_the_threshold_gives_the_minimax_design(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        rng = np.random.default_rng(42)
        npred = 4
        factors = bkd.asarray(rng.normal(size=(7, 3)))
        pred = bkd.asarray(rng.normal(size=(npred, 3)))
        g: GOptimalCriterion[Array] = GOptimalCriterion(
            LeastSquaresDesignMatrices(factors, bkd), pred, bkd
        )
        r: ROptimalCriterion[Array] = ROptimalCriterion(
            LeastSquaresDesignMatrices(factors, bkd), pred, bkd
        )

        def largest(w: Array) -> float:
            return bkd.to_float(bkd.max(g(w)))

        minimax = largest(MinimaxLocalOEDSolver(g, bkd).construct())
        at_threshold = largest(
            AVaRLocalOEDSolver(r, alpha=1.0 - 1.0 / npred, bkd=bkd).construct()
        )
        mean = largest(AVaRLocalOEDSolver(r, alpha=0.0, bkd=bkd).construct())
        bkd.assert_allclose(
            bkd.asarray([at_threshold]), bkd.asarray([minimax]), rtol=1e-5
        )
        assert mean > minimax * (1.0 + 1e-3)
