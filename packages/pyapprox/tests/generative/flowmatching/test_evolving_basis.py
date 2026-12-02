"""Tests for evolving Stieltjes basis in flow matching.

Unit tests for basis_state, basis_factory, basis_interp.
Integration tests for Gaussian transport with StieltjesFlowVF.
"""

import pytest

from pyapprox.generative.flowmatching.basis_factory import (
    StieltjesBasisFactory,
)
from pyapprox.generative.flowmatching.basis_interp import (
    IdentityInterpolator,
)
from pyapprox.generative.flowmatching.evolving_vf import (
    build_stieltjes_flow_vf,
)
from pyapprox.generative.flowmatching.fitters.least_squares import (
    LeastSquaresFitter,
    PerSliceLeastSquaresFitter,
)
from pyapprox.generative.flowmatching.linear_path import LinearPath
from pyapprox.generative.flowmatching.quad_data import FlowMatchingQuadData
from pyapprox.optimization.linear import LeastSquaresSolver
from pyapprox.probability import GaussianMarginal, UniformMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.util.backends.protocols import Array, Backend


def _gauss_hermite_quad(bkd, n):
    """Build Gauss-Hermite quadrature for N(0,1) using pyapprox."""
    marginals = [GaussianMarginal(0.0, 1.0, bkd)]
    bases_1d = create_bases_1d(marginals, bkd)
    basis = OrthonormalPolynomialBasis(bases_1d, bkd)
    pts, wts = basis.tensor_product_quadrature([n])
    return pts[0, :], wts


class TestStieltjesBasisState:
    def test_orthonormality_standard_normal(self, bkd) -> None:
        """Basis from N(0,1) GH quadrature is orthonormal."""
        nterms = 5
        n_quad = 20
        pts, wts = _gauss_hermite_quad(bkd, n_quad)
        factory = StieltjesBasisFactory(nterms, bkd)
        state = factory.build(pts, wts)

        assert state.n_basis() == nterms

        x = bkd.reshape(pts, (1, -1))
        phi = state.eval(x)  # (n_quad, nterms)

        # Phi^T @ diag(w) @ Phi should be identity
        gram = phi.T @ (bkd.reshape(wts, (-1, 1)) * phi)
        bkd.assert_allclose(gram, bkd.eye(nterms), atol=1e-10)

    def test_orthonormality_shifted_gaussian(self, bkd) -> None:
        """Basis from N(3, 0.5^2) samples is orthonormal."""
        mu, sigma = 3.0, 0.5
        nterms = 4
        n_quad = 15

        pts, wts = _gauss_hermite_quad(bkd, n_quad)
        shifted_pts = sigma * pts + mu

        factory = StieltjesBasisFactory(nterms, bkd)
        state = factory.build(shifted_pts, wts)

        x = bkd.reshape(shifted_pts, (1, -1))
        phi = state.eval(x)

        gram = phi.T @ (bkd.reshape(wts, (-1, 1)) * phi)
        bkd.assert_allclose(gram, bkd.eye(nterms), atol=1e-10)

    def test_derivatives(self, bkd) -> None:
        """Finite difference check on polynomial derivatives."""
        nterms = 4
        n_quad = 15
        pts, wts = _gauss_hermite_quad(bkd, n_quad)
        factory = StieltjesBasisFactory(nterms, bkd)
        state = factory.build(pts, wts)

        x0 = bkd.array([[0.5]])
        h = 1e-7
        xp = bkd.array([[0.5 + h]])
        xm = bkd.array([[0.5 - h]])

        dphi = state.eval_derivatives(x0, order=1)  # (1, nterms)
        fd = (state.eval(xp) - state.eval(xm)) / (2 * h)
        bkd.assert_allclose(dphi, fd, rtol=1e-5)


class TestIdentityInterpolator:
    def test_exact_lookup(self, bkd) -> None:
        """Exact t lookup returns correct state."""
        nterms = 3
        pts, wts = _gauss_hermite_quad(bkd, 10)
        factory = StieltjesBasisFactory(nterms, bkd)

        states = []
        t_vals = [0.2, 0.5, 0.8]
        for mu in [0.0, 1.0, 2.0]:
            states.append(factory.build(pts + mu, wts))

        interp = IdentityInterpolator(bkd.asarray(t_vals), states, bkd)

        assert interp.n_states() == 3
        retrieved = interp(0.5)
        bkd.assert_allclose(retrieved.rcoefs(), states[1].rcoefs())

    def test_missing_t_raises(self, bkd) -> None:
        """Strict lookup raises for missing t."""
        nterms = 3
        pts, wts = _gauss_hermite_quad(bkd, 10)
        factory = StieltjesBasisFactory(nterms, bkd)
        state = factory.build(pts, wts)

        interp = IdentityInterpolator(bkd.asarray([0.5]), [state], bkd)

        with pytest.raises(ValueError, match="not found"):
            interp(0.9)

    def test_mismatched_lengths_raise(self, bkd) -> None:
        """One state per time value is required."""
        pts, wts = _gauss_hermite_quad(bkd, 10)
        state = StieltjesBasisFactory(3, bkd).build(pts, wts)
        with pytest.raises(ValueError, match="entries but states"):
            IdentityInterpolator(bkd.asarray([0.2, 0.5]), [state], bkd)


def _build_evolving_gaussian_setup(
    bkd, mu_target, sigma_target, nterms, n_t=8, n_x=15, n_legendre=1
):
    """Build StieltjesFlowVF for N(0,1) -> N(mu, sigma^2) transport.

    Uses tensor product quad: Uniform t x Gauss-Hermite x0, paired
    x1 = sigma * x0 + mu.
    """
    # Quad over (t, x0)
    quad_marginals = [UniformMarginal(0.0, 1.0, bkd), GaussianMarginal(0.0, 1.0, bkd)]
    quad_bases_1d = create_bases_1d(quad_marginals, bkd)
    quad_basis = OrthonormalPolynomialBasis(quad_bases_1d, bkd)
    quad_pts, quad_wts = quad_basis.tensor_product_quadrature([n_t, n_x])

    t_all = quad_pts[0:1, :]  # (1, n_quad)
    x0_all = quad_pts[1:2, :]  # (1, n_quad)
    x1_all = sigma_target * x0_all + mu_target

    path = LinearPath(bkd)
    quad_data = FlowMatchingQuadData(
        t=t_all,
        x0=x0_all,
        x1=x1_all,
        weights=quad_wts,
        bkd=bkd,
    )

    vf = build_stieltjes_flow_vf(quad_data, path, nterms, bkd, n_legendre=n_legendre)
    return vf, path, quad_data


class TestStieltjesFlowVF:
    def test_basis_matrix_shape(self, bkd) -> None:
        """Basis matrix has correct shape."""
        nterms = 4
        vf, _, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
        )
        phi = vf.basis_matrix(bkd.vstack([qd.t(), qd.x0()]))
        assert phi.shape == (qd.n_quad(), nterms)

    def test_nterms_and_nvars(self, bkd) -> None:
        """Check dimension queries."""
        nterms = 5
        vf, _, _ = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
        )
        assert vf.nterms() == nterms
        assert vf.nvars() == 2
        assert vf.nqoi() == 1

    def test_coefficients_roundtrip(self, bkd) -> None:
        """get/set coefficients roundtrip."""
        nterms = 3
        vf, _, _ = _build_evolving_gaussian_setup(
            bkd,
            0.0,
            1.0,
            nterms,
            n_t=4,
            n_x=8,
        )
        coef = bkd.ones((nterms, 1))
        vf.set_coefficients(coef)
        bkd.assert_allclose(vf.get_coefficients(), coef)

    def test_hyp_list_sync(self, bkd) -> None:
        """HyperParameterList syncs with coefficients."""
        nterms = 3
        vf, _, _ = _build_evolving_gaussian_setup(
            bkd,
            0.0,
            1.0,
            nterms,
            n_t=4,
            n_x=8,
        )
        hl = vf.hyp_list()
        vals = bkd.ones((nterms,)) * 2.0
        hl.set_values(vals)
        vf.sync_params()
        expected = bkd.reshape(vals, (nterms, 1))
        bkd.assert_allclose(vf.get_coefficients(), expected)

    def test_jacobian_batch_shape(self, bkd) -> None:
        """Jacobian batch has correct shape."""
        nterms = 4
        vf, path, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
        )
        # Fit so coefficients are non-trivial
        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])
        fitted = LeastSquaresFitter(bkd).fit(vf, path, qd).surrogate()

        jac = fitted.jacobian_batch(vf_input)
        n = vf_input.shape[1]
        assert jac.shape == (n, 1, 2)


class TestGaussianTransportEvolving:
    def test_training_loss_near_zero(self, bkd) -> None:
        """Gaussian VF is affine in x_t, so loss should be near zero."""
        nterms = 4
        vf, path, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=8,
            n_x=15,
        )
        result = LeastSquaresFitter(bkd).fit(vf, path, qd)
        assert result.training_loss() < 1e-8, (
            f"Expected loss < 1e-8, got {result.training_loss():.2e}"
        )

    def test_insufficient_points_raises(self, bkd) -> None:
        """Raise when too few points per t value."""
        # Build quad with only 3 points per t but request nterms=5
        quad_marginals = [
            UniformMarginal(0.0, 1.0, bkd),
            GaussianMarginal(0.0, 1.0, bkd),
        ]
        quad_bases_1d = create_bases_1d(quad_marginals, bkd)
        quad_basis = OrthonormalPolynomialBasis(quad_bases_1d, bkd)
        quad_pts, quad_wts = quad_basis.tensor_product_quadrature([4, 3])

        t_all = quad_pts[0:1, :]
        x0_all = quad_pts[1:2, :]
        x1_all = x0_all + 1.0

        path = LinearPath(bkd)
        qd = FlowMatchingQuadData(
            t=t_all,
            x0=x0_all,
            x1=x1_all,
            weights=quad_wts,
            bkd=bkd,
        )

        with pytest.raises(ValueError, match="Insufficient points"):
            build_stieltjes_flow_vf(qd, path, nterms=5, bkd=bkd)


class TestLegendreTimeExpansion:
    def test_n_legendre_1_matches_shared_coefs(self, bkd) -> None:
        """n_legendre=1 produces same basis matrix as original shared-coef."""
        nterms = 4
        vf1, _, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
            n_legendre=1,
        )
        path = LinearPath(bkd)
        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])

        phi1 = vf1.basis_matrix(vf_input)
        assert phi1.shape == (qd.n_quad(), nterms)

        # With n_legendre=1, psi_0(t) = 1 (constant), so the basis
        # matrix should equal what we'd get from just phi_n(x).
        # Build a second VF with n_legendre=3 and check its first
        # n_basis columns match (they correspond to psi_0 = const).
        vf3, _, _ = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
            n_legendre=3,
        )
        phi3 = vf3.basis_matrix(vf_input)
        assert phi3.shape == (qd.n_quad(), nterms * 3)

        # Columns 0, 3, 6, 9 (every n_legendre-th) correspond to psi_0.
        # But actually columns are indexed (n, j) so column n*P + j.
        # For n_legendre=1: col n = phi_n * psi_0
        # For n_legendre=3: col n*3 + 0 = phi_n * psi_0
        # psi_0 on [0,1] = 1 (constant), so phi_n * psi_0 = phi_n * 1.
        for n in range(nterms):
            bkd.assert_allclose(
                phi1[:, n],
                phi3[:, n * 3],
                atol=1e-12,
            )

    @pytest.mark.parametrize("n_leg", [1, 4])
    def test_time_dependent_coefs_gaussian(self, bkd, n_leg: int) -> None:
        """Gaussian transport: both n_legendre=1 and =4 achieve loss < 1e-8."""
        nterms = 4
        vf, path, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=8,
            n_x=15,
            n_legendre=n_leg,
        )
        result = LeastSquaresFitter(bkd).fit(vf, path, qd)
        assert result.training_loss() < 1e-8, (
            f"n_legendre={n_leg}: loss {result.training_loss():.2e} >= 1e-8"
        )


class TestIdentityInterpolatorPerSlice:
    def test_raises_at_non_training_t(self, bkd) -> None:
        """IdentityInterpolator raises at non-training t values."""
        nterms = 3
        pts, wts = _gauss_hermite_quad(bkd, 10)
        factory = StieltjesBasisFactory(nterms, bkd)
        states = [factory.build(pts, wts), factory.build(pts + 1.0, wts)]

        interp = IdentityInterpolator(bkd.asarray([0.3, 0.7]), states, bkd)

        with pytest.raises(ValueError, match="not found"):
            interp(0.5)


class _RecordingSolver:
    """Least-squares solver that records each call's rows and weights."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._inner = LeastSquaresSolver(bkd)
        self._calls: list[tuple[int, Array]] = []

    def calls(self) -> list[tuple[int, Array]]:
        return self._calls

    def solve(
        self, basis_matrix: Array, values: Array, weights: Array | None = None
    ) -> Array:
        if weights is None:
            raise AssertionError("per-slice fitter must pass weights")
        self._calls.append((basis_matrix.shape[0], weights))
        return self._inner.solve(basis_matrix, values, weights)


def _build_per_slice_gaussian_setup(
    bkd, mu_target, sigma_target, nterms, n_t=8, n_x=15
):
    """Build per-slice StieltjesFlowVF for Gaussian transport."""
    quad_marginals = [UniformMarginal(0.0, 1.0, bkd), GaussianMarginal(0.0, 1.0, bkd)]
    quad_bases_1d = create_bases_1d(quad_marginals, bkd)
    quad_basis = OrthonormalPolynomialBasis(quad_bases_1d, bkd)
    quad_pts, quad_wts = quad_basis.tensor_product_quadrature([n_t, n_x])

    t_all = quad_pts[0:1, :]
    x0_all = quad_pts[1:2, :]
    x1_all = sigma_target * x0_all + mu_target

    path = LinearPath(bkd)
    quad_data = FlowMatchingQuadData(
        t=t_all,
        x0=x0_all,
        x1=x1_all,
        weights=quad_wts,
        bkd=bkd,
    )

    vf = build_stieltjes_flow_vf(
        quad_data,
        path,
        nterms,
        bkd,
        per_slice=True,
    )
    return vf, path, quad_data


class TestPerSliceStrategy:
    def test_per_slice_velocity_at_training_nodes(self, bkd) -> None:
        """Per-slice GH+Stieltjes gives near-machine-precision velocity."""
        nterms = 4
        n_t, n_x = 8, 15
        vf, path, qd = _build_per_slice_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=n_t,
            n_x=n_x,
        )

        # Fit via LeastSquaresFitter (weighted)
        result = PerSliceLeastSquaresFitter(bkd).fit(vf, path, qd)
        fitted_vf = result.surrogate()

        # Evaluate at training points
        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])
        u_t = path.target_field(qd.t(), qd.x0(), qd.x1())

        v_pred = fitted_vf(vf_input)
        # Per-slice with GH quadrature should give very low error
        err = bkd.to_float(bkd.max(bkd.abs(v_pred - u_t)))
        assert err < 1e-8, f"Per-slice velocity error {err:.2e} too large"

    def test_per_slice_training_loss_near_zero(self, bkd) -> None:
        """Per-slice Gaussian transport achieves near-zero training loss."""
        nterms = 4
        vf, path, qd = _build_per_slice_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=8,
            n_x=15,
        )
        result = PerSliceLeastSquaresFitter(bkd).fit(vf, path, qd)
        assert result.training_loss() < 1e-8, (
            f"Per-slice loss {result.training_loss():.2e} >= 1e-8"
        )

    def test_per_slice_jacobian_shape(self, bkd) -> None:
        """Per-slice jacobian has correct shape."""
        nterms = 4
        vf, path, qd = _build_per_slice_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=4,
            n_x=8,
        )
        result = PerSliceLeastSquaresFitter(bkd).fit(vf, path, qd)
        fitted_vf = result.surrogate()

        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])
        jac = fitted_vf.jacobian_batch(vf_input)
        n = vf_input.shape[1]
        assert jac.shape == (n, 1, 2)

    def test_injected_solver_gets_each_slice_and_its_weights(
        self, bkd: Backend[Array]
    ) -> None:
        """The injected solver is called once per time node.

        Each call receives that slice's rows and the slice's combined
        weights (uniform time weight, so the quadrature weights), and the
        fit matches the default solver's.
        """
        nterms = 4
        n_t, n_x = 4, 8
        vf, path, qd = _build_per_slice_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=n_t,
            n_x=n_x,
        )
        solver = _RecordingSolver(bkd)
        result = PerSliceLeastSquaresFitter(bkd, solver).fit(vf, path, qd)

        assert len(solver.calls()) == n_t
        t_row = qd.t()[0, :]
        for t_val, (nrows, weights) in zip(
            bkd.to_numpy(vf.time_nodes()), solver.calls()
        ):
            indices = bkd.where(bkd.abs(t_row - float(t_val)) < 1e-12)[0]
            assert nrows == n_x
            bkd.assert_allclose(weights, qd.weights()[indices], rtol=1e-12)

        default = PerSliceLeastSquaresFitter(bkd).fit(vf, path, qd)
        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])
        bkd.assert_allclose(
            result.surrogate()(vf_input),
            default.surrogate()(vf_input),
            rtol=1e-12,
        )

    def test_per_slice_basis_matrix_raises(self, bkd) -> None:
        """Per-slice strategy raises on basis_matrix()."""
        nterms = 3
        vf, _, _ = _build_per_slice_gaussian_setup(
            bkd,
            0.0,
            1.0,
            nterms,
            n_t=4,
            n_x=8,
        )
        with pytest.raises(NotImplementedError, match="PerSliceStrategy"):
            vf.basis_matrix(bkd.zeros((2, 5)))

    def test_per_slice_hyp_list_raises(self, bkd) -> None:
        """Per-slice strategy raises on hyp_list()."""
        nterms = 3
        vf, _, _ = _build_per_slice_gaussian_setup(
            bkd,
            0.0,
            1.0,
            nterms,
            n_t=4,
            n_x=8,
        )
        with pytest.raises(NotImplementedError, match="PerSliceStrategy"):
            vf.hyp_list()

    def test_per_slice_raises_at_non_training_t(self, bkd) -> None:
        """Per-slice strategy raises when evaluated at non-training t."""
        nterms = 4
        vf, path, qd = _build_per_slice_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=8,
            n_x=15,
        )
        result = PerSliceLeastSquaresFitter(bkd).fit(vf, path, qd)
        fitted_vf = result.surrogate()

        t_mid = 0.37
        x_test = bkd.asarray([[0.5]])
        t_test = bkd.full((1, 1), t_mid)
        vf_input = bkd.vstack([t_test, x_test])

        with pytest.raises(ValueError, match="not found"):
            fitted_vf(vf_input)

    def test_kronecker_regression(self, bkd) -> None:
        """KroneckerStrategy matches old behavior exactly."""
        nterms = 4
        n_t, n_x = 8, 15
        # Build Kronecker VF (default)
        vf_kron, path, qd = _build_evolving_gaussian_setup(
            bkd,
            2.0,
            0.5,
            nterms,
            n_t=n_t,
            n_x=n_x,
            n_legendre=1,
        )
        result_kron = LeastSquaresFitter(bkd).fit(vf_kron, path, qd)

        # Evaluate
        x_t = path.interpolate(qd.t(), qd.x0(), qd.x1())
        vf_input = bkd.vstack([qd.t(), x_t])
        v_kron = result_kron.surrogate()(vf_input)

        # Should be a valid velocity field
        u_t = path.target_field(qd.t(), qd.x0(), qd.x1())
        err = bkd.to_float(bkd.max(bkd.abs(v_kron - u_t)))
        assert err < 1e-8
