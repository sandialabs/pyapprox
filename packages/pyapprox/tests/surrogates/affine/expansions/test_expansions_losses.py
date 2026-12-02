"""Tests for BasisExpansionMSELoss."""

import numpy as np
import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ScipyTrustConstr,
)
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.expansions.fitters import (
    LeastSquaresFitter,
)
from pyapprox.surrogates.affine.expansions.losses import (
    BasisExpansionMSELoss,
)
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.util.backends.protocols import Array, Backend


class TestBasisExpansionMSELoss:
    @pytest.fixture(autouse=True)
    def _seed(self) -> None:
        np.random.seed(42)

    def _create_expansion(
        self, bkd: Backend[Array], nvars: int, max_level: int, nqoi: int = 1
    ) -> BasisExpansion[Array]:
        marginals = [UniformMarginal(-1.0, 1.0, bkd) for _ in range(nvars)]
        bases_1d = create_bases_1d(marginals, bkd)
        indices = compute_hyperbolic_indices(nvars, max_level, 1.0, bkd)
        basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
        return BasisExpansion(basis, bkd, nqoi=nqoi)

    def test_loss_value_correct(self, bkd: Backend[Array]) -> None:
        """Loss computes correct MSE."""
        expansion = self._create_expansion(bkd, nvars=2, max_level=3)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 20)))
        values = bkd.asarray(np.random.randn(1, 20))

        loss = BasisExpansionMSELoss(expansion, samples, values, bkd)
        params = bkd.asarray(np.random.randn(loss.nvars(), 1))

        # Manual computation
        Phi = expansion.basis_matrix(samples)
        params_2d = bkd.reshape(params[:, 0], (-1, 1))
        residual = Phi @ params_2d - values.T
        expected = 0.5 * float(bkd.sum(residual**2)) / 20

        actual = float(loss(params)[0, 0])
        bkd.assert_allclose(
            bkd.asarray([actual]),
            bkd.asarray([expected]),
            rtol=1e-10,
        )

    def test_jacobian_matches_finite_difference(self, bkd: Backend[Array]) -> None:
        """The gradient passes DerivativeChecker (error ratio at most
        1e-6)."""
        expansion = self._create_expansion(bkd, nvars=2, max_level=3)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 20)))
        values = bkd.asarray(np.random.randn(1, 20))

        loss = BasisExpansionMSELoss(expansion, samples, values, bkd)
        params = bkd.asarray(np.random.randn(loss.nvars(), 1))

        checker = DerivativeChecker(loss)
        errors = checker.check_derivatives(params, relative=True, verbosity=0)
        assert bkd.to_float(checker.error_ratio(errors[0])) <= 1e-6

    @pytest.mark.slow_on("TorchBkd")
    def test_hvp_matches_finite_difference(self, bkd: Backend[Array]) -> None:
        """The HVP passes DerivativeChecker against differences of the
        gradient. The gradient of the MSE is affine, so the differences
        carry no truncation error and the smallest relative error is
        bounded (below 1e-6) rather than the ratio."""
        expansion = self._create_expansion(bkd, nvars=2, max_level=3)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 20)))
        values = bkd.asarray(np.random.randn(1, 20))

        loss = BasisExpansionMSELoss(expansion, samples, values, bkd)
        params = bkd.asarray(np.random.randn(loss.nvars(), 1))

        checker = DerivativeChecker(loss)
        errors = checker.check_derivatives(params, relative=True, verbosity=0)
        assert len(errors) == 2
        assert bkd.to_float(bkd.min(errors[1])) <= 1e-6

    def test_scipy_trust_constr_recovers_lstsq_solution(
        self, bkd: Backend[Array]
    ) -> None:
        """ScipyTrustConstr minimizing MSE gives same result as LeastSquaresFitter."""
        expansion_direct = self._create_expansion(bkd, nvars=2, max_level=3)
        expansion_iter = self._create_expansion(bkd, nvars=2, max_level=3)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 50)))
        values = bkd.asarray(np.random.randn(1, 50))

        # Direct solver
        direct_result = LeastSquaresFitter(bkd).fit(expansion_direct, samples, values)

        # Iterative via ScipyTrustConstr
        loss = BasisExpansionMSELoss(expansion_iter, samples, values, bkd)

        optimizer = ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000, gtol=1e-10)
        nvars = loss.nvars()
        bounds = bkd.hstack(
            [
                bkd.full((nvars, 1), -1e10),
                bkd.full((nvars, 1), 1e10),
            ]
        )
        init_params = bkd.zeros((nvars, 1))
        result = optimizer.minimize(
            Formulation(BackendObjective(loss), bounds), Iterate(init_params)
        )

        iter_params = bkd.reshape(result.optima()[:, 0], (-1, 1))

        # Compare solutions
        bkd.assert_allclose(
            iter_params,
            direct_result.params(),
            rtol=1e-4,
            atol=1e-6,
        )

    def test_multi_qoi(self, bkd: Backend[Array]) -> None:
        """Loss works with multiple QoIs."""
        expansion = self._create_expansion(bkd, nvars=2, max_level=2, nqoi=2)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 30)))
        values = bkd.asarray(np.random.randn(2, 30))

        loss = BasisExpansionMSELoss(expansion, samples, values, bkd)

        # Verify nvars is correct
        assert loss.nvars() == expansion.nterms() * 2

        # Verify loss can be computed
        params = bkd.asarray(np.random.randn(loss.nvars(), 1))
        loss_val = loss(params)
        assert loss_val.shape == (1, 1)

        # Verify jacobian shape
        jac = loss.jacobian(params)
        assert jac.shape == (1, loss.nvars())

        # Verify hvp shape
        vec = bkd.asarray(np.random.randn(loss.nvars(), 1))
        hvp_result = loss.hvp(params, vec)
        assert hvp_result.shape == (loss.nvars(), 1)
