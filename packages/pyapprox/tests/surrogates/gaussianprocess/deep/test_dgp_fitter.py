"""Tests for DGPMaximumLikelihoodFitter (Phase 9)."""

from typing import Dict, Hashable, Tuple

import networkx as nx
import numpy as np
import pytest

from pyapprox.kernels.matern import Matern52Kernel
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.adam.adam_optimizer import AdamOptimizer
from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
from pyapprox.optimization.minimize.chained.chained import Chained
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_lbfgsb import ScipyLBFGSB
from pyapprox.surrogates.gaussianprocess.deep.deep_gp import (
    DeepGaussianProcess,
)
from pyapprox.surrogates.gaussianprocess.deep.layer import DGPLayer
from pyapprox.surrogates.gaussianprocess.deep.propagator import (
    LayerPropagator,
)
from pyapprox.surrogates.gaussianprocess.deep_gp_loss import DGPELBOLoss
from pyapprox.surrogates.gaussianprocess.fitters.deep_gp_fitter import (
    DGPMaximumLikelihoodFitter,
    MFDGPSequentialFitter,
)
from pyapprox.surrogates.gaussianprocess.fitters.results import (
    GPOptimizedFitResult,
)
from pyapprox.surrogates.gaussianprocess.inducing.inducing_points import (
    InducingPoints,
)
from pyapprox.surrogates.gaussianprocess.inducing.variational_distribution import (
    GaussianVariationalDistribution,
)
from pyapprox.surrogates.gaussianprocess.likelihoods.gaussian import (
    GaussianLikelihood,
)
from pyapprox.surrogates.gaussianprocess.mean_functions import ZeroMean
from pyapprox.util.backends.protocols import Array, Backend


def _make_layer(
    bkd: Backend[Array],
    nvars: int = 1,
    num_inducing: int = 5,
    noise_std: float = 0.1,
    with_likelihood: bool = True,
    fixed: bool = False,
    seed: int = 42,
) -> DGPLayer[Array]:
    rng = np.random.RandomState(seed)
    kernel: Matern52Kernel[Array] = Matern52Kernel(
        lenscale=bkd.asarray([1.0] * nvars),
        lenscale_bounds=(0.1, 10.0),
        nvars=nvars,
        bkd=bkd,
        fixed=fixed,
    )
    mean = ZeroMean(bkd)
    locs = bkd.array(rng.randn(nvars, num_inducing))
    ip = InducingPoints(
        nvars=nvars,
        num_inducing=num_inducing,
        bkd=bkd,
        inducing_locations=locs,
        inducing_bounds=(-5.0, 5.0),
    )
    vd = GaussianVariationalDistribution(num_inducing, bkd)
    lik = None
    if with_likelihood:
        lik = GaussianLikelihood(noise_std, (1e-6, 1.0), bkd)
    return DGPLayer(kernel, mean, ip, vd, bkd, likelihood=lik)


class TestDGPFitterNoActiveParams:
    def test_no_optimization_when_all_fixed(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_node(0)
        layer = _make_layer(bkd, nvars=1, num_inducing=3, fixed=True, seed=10)
        layer.inducing_points().hyp_list().set_all_inactive()
        layer.variational_dist().hyp_list().set_all_inactive()
        if layer.likelihood() is not None:
            layer.likelihood().hyp_list().set_all_inactive()

        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(dag, {0: layer}, prop, bkd)

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 8))
        y = bkd.array(np.sin(rng.randn(1, 8)))
        data = {0: (X, y)}

        fitter = DGPMaximumLikelihoodFitter(bkd, n_propagation=1)
        result = fitter.fit(dgp, data)

        assert isinstance(result, GPOptimizedFitResult)
        assert result.optimization_result() is None


class TestDGPFitterSingleLayer:
    def test_neg_elbo_decreases(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_node(0)
        layer = _make_layer(bkd, nvars=1, num_inducing=4, seed=10)
        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(dag, {0: layer}, prop, bkd)

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 10))
        y = bkd.array(np.sin(X))
        data = {0: (X, y)}

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=200)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        result = fitter.fit(dgp, data)

        assert isinstance(result, GPOptimizedFitResult)
        initial_nll = float(bkd.to_numpy(result.neg_log_marginal_likelihood())[0, 0])
        from pyapprox.surrogates.gaussianprocess.deep_gp_loss import (
            DGPELBOLoss,
        )

        initial_loss = DGPELBOLoss(dgp, data, n_propagation=1)
        initial_val = float(
            bkd.to_numpy(initial_loss(dgp.hyp_list().get_active_values()))[0, 0]
        )
        assert initial_nll < initial_val

    def test_fitted_dgp_can_predict(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_node(0)
        layer = _make_layer(bkd, nvars=1, num_inducing=4, seed=10)
        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(dag, {0: layer}, prop, bkd)

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 10))
        y = bkd.array(np.sin(X))
        data = {0: (X, y)}

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=100)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        result = fitter.fit(dgp, data)

        fitted_dgp = result.surrogate()
        assert fitted_dgp.is_fitted()

        X_test = bkd.array(rng.randn(1, 5))
        mean = fitted_dgp.predict(X_test)
        std = fitted_dgp.predict_std(X_test)
        assert mean.shape == (1, 5)
        assert std.shape == (1, 5)
        assert np.all(np.isfinite(bkd.to_numpy(mean)))
        assert np.all(np.isfinite(bkd.to_numpy(std)))

    def test_result_predict_delegates(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_node(0)
        layer = _make_layer(bkd, nvars=1, num_inducing=3, seed=10)
        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(dag, {0: layer}, prop, bkd)

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 6))
        y = bkd.array(np.sin(X))
        data = {0: (X, y)}

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=50)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        result = fitter.fit(dgp, data)

        X_test = bkd.array(rng.randn(1, 3))
        surr = result.surrogate()
        bkd.assert_allclose(surr.predict(X_test), surr(X_test), rtol=1e-12)

    def test_clone_independence(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_node(0)
        layer = _make_layer(bkd, nvars=1, num_inducing=3, seed=10)
        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(dag, {0: layer}, prop, bkd)

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 6))
        y = bkd.array(np.sin(X))
        data = {0: (X, y)}

        old_vals = bkd.to_numpy(dgp.hyp_list().get_values()).copy()

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=50)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        fitter.fit(dgp, data)

        bkd.assert_allclose(
            dgp.hyp_list().get_values(),
            bkd.array(old_vals),
            rtol=1e-12,
        )


class TestTorchAdamOptimizer:
    def test_torch_adam_matches_generic_adam(self, torch_bkd):
        """The stateful TorchAdamOptimizer, run directly on the ELBO loss,
        reaches the generic AdamOptimizer's fit."""
        import torch

        bkd = torch_bkd

        def _fit_with(optimizer_cls, seed=42):
            torch.manual_seed(seed)
            np.random.seed(seed)
            loss = _dgp_loss(bkd)
            optimizer = optimizer_cls(lr=1e-2, maxiter=200, verbosity=0)
            optimizer.bind(loss, loss.hyp_list().get_active_bounds())
            x = optimizer.minimize(_dgp_start(loss)).optima()
            return float(bkd.to_numpy(loss(x))[0, 0])

        from pyapprox.optimization.minimize.adam.torch_adam_optimizer import (
            TorchAdamOptimizer,
        )

        nll_generic = _fit_with(AdamOptimizer)
        nll_torch = _fit_with(TorchAdamOptimizer)

        assert abs(nll_generic - nll_torch) / abs(nll_generic) < 1e-4


def _dgp_loss(bkd: Backend[Array]) -> DGPELBOLoss[Array]:
    """The ELBO loss of a one-layer deep GP fit to sin(x) at 10 points,
    built afresh so each run starts from the same hyperparameters."""
    dag = nx.DiGraph()
    dag.add_node(0)
    layer = _make_layer(bkd, nvars=1, num_inducing=4, seed=10)
    dgp = DeepGaussianProcess(dag, {0: layer}, LayerPropagator(bkd), bkd)
    X = bkd.array(np.random.RandomState(0).randn(1, 10))
    return DGPELBOLoss(dgp, {0: (X, bkd.sin(X))}, n_propagation=1)


def _dgp_start(loss: DGPELBOLoss[Array]) -> Array:
    values = loss.hyp_list().get_active_values()
    return loss.bkd().reshape(values, (values.shape[0], 1))


class TestBackendAdamOnDeepGP:
    def test_matches_todays_adam(self, torch_bkd: Backend[Array]) -> None:
        """200 steps at lr 1e-2 through the loss's autograd gradient: the
        same fit as ``AdamOptimizer``."""
        bkd = torch_bkd
        old_loss = _dgp_loss(bkd)
        old: AdamOptimizer[Array] = AdamOptimizer(lr=1e-2, maxiter=200)
        old.bind(old_loss, old_loss.hyp_list().get_active_bounds())
        old_x = old.minimize(_dgp_start(old_loss)).optima()
        loss = _dgp_loss(bkd)
        result = BackendAdam(bkd, lr=1e-2, maxiter=200).minimize(
            Formulation(BackendObjective(loss), loss.hyp_list().get_active_bounds()),
            Iterate(_dgp_start(loss)),
        )
        assert result.success() and result.nit() == 200
        bkd.assert_allclose(loss(result.optima()), old_loss(old_x), rtol=1e-4)
        bkd.assert_allclose(
            bkd.asarray([result.fun()]), loss(result.optima())[0], rtol=1e-12
        )


class TestDGPFitterChain:
    def test_chain_neg_elbo_decreases(self, torch_bkd):
        bkd = torch_bkd
        dag = nx.DiGraph()
        dag.add_edge(0, 1)
        layer0 = _make_layer(
            bkd, nvars=1, num_inducing=3, with_likelihood=False, seed=10
        )
        layer1 = _make_layer(bkd, nvars=2, num_inducing=3, seed=20)
        prop = LayerPropagator(bkd)
        dgp = DeepGaussianProcess(
            dag,
            {0: layer0, 1: layer1},
            prop,
            bkd,
        )

        rng = np.random.RandomState(0)
        X = bkd.array(rng.randn(1, 8))
        y = bkd.array(np.sin(rng.randn(1, 8)))
        data = {1: (X, y)}

        from pyapprox.surrogates.gaussianprocess.deep_gp_loss import (
            DGPELBOLoss,
        )

        initial_loss = DGPELBOLoss(dgp, data, n_propagation=1)
        initial_val = float(
            bkd.to_numpy(initial_loss(dgp.hyp_list().get_active_values()))[0, 0]
        )

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=200)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        result = fitter.fit(dgp, data)

        final_nll = float(bkd.to_numpy(result.neg_log_marginal_likelihood())[0, 0])
        assert final_nll < initial_val


class TestDGPFitterConvergence:
    """Tests verifying the fitter converges to known optima."""

    def test_single_layer_fit_reaches_titsias_optimum(self, torch_bkd):
        """Single-layer DGP at M=N: Adam reaches the closed-form
        Titsias optimum to within 0.01 nat."""
        from pyapprox.surrogates.gaussianprocess.deep_gp_loss import (
            DGPELBOLoss,
        )
        from pyapprox.surrogates.gaussianprocess.inducing.titsias import (
            titsias_optimal_whitened_q_u,
        )

        bkd = torch_bkd
        rng = np.random.RandomState(42)
        nvars = 1
        N = 8
        noise_std = 0.1
        noise_var = noise_std**2
        nugget = 1e-8

        X_train = bkd.array(rng.randn(nvars, N))
        y_train = bkd.array(np.sin(rng.randn(1, N)))

        kernel_ref = Matern52Kernel(
            lenscale=[1.0],
            lenscale_bounds=(0.1, 10.0),
            nvars=nvars,
            bkd=bkd,
            fixed=True,
        )
        K_uu = kernel_ref(X_train, X_train) + bkd.eye(N) * nugget
        L_uu = bkd.cholesky(K_uu)
        m_star, L_star = titsias_optimal_whitened_q_u(
            K_uu,
            kernel_ref(X_train, X_train),
            y_train[0, :],
            bkd.asarray([noise_var]),
            L_uu,
            bkd,
        )

        ip_opt = InducingPoints(
            nvars=nvars,
            num_inducing=N,
            bkd=bkd,
            inducing_locations=X_train,
            inducing_bounds=(-10.0, 10.0),
        )
        vd_opt = GaussianVariationalDistribution(N, bkd, m_star, L_star)
        lik_opt = GaussianLikelihood(noise_std, (1e-8, 1.0), bkd)
        layer_opt = DGPLayer(
            kernel_ref,
            ZeroMean(bkd),
            ip_opt,
            vd_opt,
            bkd,
            likelihood=lik_opt,
            nugget=nugget,
        )
        ip_opt.hyp_list().set_all_inactive()
        vd_opt.hyp_list().set_all_inactive()
        lik_opt.hyp_list().set_all_inactive()

        dag = nx.DiGraph()
        dag.add_node(0)
        prop_opt = LayerPropagator(bkd)
        dgp_opt = DeepGaussianProcess(dag, {0: layer_opt}, prop_opt, bkd)
        loss_opt = DGPELBOLoss(dgp_opt, {0: (X_train, y_train)})
        optimal_neg_elbo = float(
            bkd.to_numpy(loss_opt(dgp_opt.hyp_list().get_active_values()))[0, 0]
        )

        kernel_init = Matern52Kernel(
            lenscale=[1.0],
            lenscale_bounds=(0.1, 10.0),
            nvars=nvars,
            bkd=bkd,
            fixed=True,
        )
        ip_init = InducingPoints(
            nvars=nvars,
            num_inducing=N,
            bkd=bkd,
            inducing_locations=X_train,
            inducing_bounds=(-10.0, 10.0),
        )
        vd_init = GaussianVariationalDistribution(N, bkd)
        lik_init = GaussianLikelihood(noise_std, (1e-8, 1.0), bkd)
        layer_init = DGPLayer(
            kernel_init,
            ZeroMean(bkd),
            ip_init,
            vd_init,
            bkd,
            likelihood=lik_init,
            nugget=nugget,
        )
        kernel_init.hyp_list().set_all_inactive()
        ip_init.hyp_list().set_all_inactive()
        lik_init.hyp_list().set_all_inactive()

        prop_init = LayerPropagator(bkd)
        dgp_init = DeepGaussianProcess(dag, {0: layer_init}, prop_init, bkd)

        optimizer = BackendAdam(bkd, lr=1e-2, maxiter=2000)
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=optimizer,
            n_propagation=1,
        )
        result = fitter.fit(dgp_init, {0: (X_train, y_train)})

        fitted_neg_elbo = float(
            bkd.to_numpy(result.neg_log_marginal_likelihood())[0, 0]
        )

        assert abs(fitted_neg_elbo - optimal_neg_elbo) < 0.01, (
            f"Adam did not reach Titsias optimum: "
            f"fitted neg_elbo = {fitted_neg_elbo:.6f}, "
            f"optimal neg_elbo = {optimal_neg_elbo:.6f}, "
            f"gap = {fitted_neg_elbo - optimal_neg_elbo:.6f} nats"
        )

    @pytest.mark.slow_on("*")
    def test_two_layer_linear_kernel_layer1_reaches_titsias(self, torch_bkd):
        """2-layer DGP with linear kernels, layer 0 q(u) FROZEN at a
        chosen near-deterministic state, layer 1 q(u) free. Adam->L-BFGS-B
        should reach the Titsias-optimal layer-1 q(u).

        Uses 2D inputs to avoid linear-kernel rank deficiency (K = X.T @ X
        is rank min(d_x, M); 1D gives rank 1 with dreadful conditioning).

        With layer 0 frozen, the propagated input to layer 1 is
        approximately [X, mu_0(X)] (deterministic because L_tilde_0 is
        tiny). The Titsias formula gives layer 1's closed-form optimum
        for this fixed augmented input.

        EXERCISES: 2-layer propagation with GH, ChainedOptimizer
        (Adam -> L-BFGS-B), Titsias closed-form comparison at layer 1.
        """
        from pyapprox.kernels.linear import LinearKernel
        from pyapprox.surrogates.gaussianprocess.deep.quadrature import (
            TensorProductGHRule,
        )
        from pyapprox.surrogates.gaussianprocess.deep_gp_loss import (
            DGPELBOLoss,
        )
        from pyapprox.surrogates.gaussianprocess.inducing.titsias import (
            titsias_optimal_whitened_q_u,
        )

        bkd = torch_bkd
        rng = np.random.RandomState(42)
        nvars_x = 2
        N = 8
        signal_var = 1.0
        noise_std = 0.1
        noise_var = noise_std**2
        nugget = 1e-6

        X_train = bkd.array(rng.randn(nvars_x, N))
        X_np = bkd.to_numpy(X_train)
        y_train = bkd.array((X_np[0, :] * X_np[1, :]).reshape(1, -1))

        # --- Layer 0: frozen at a chosen near-deterministic q(u_0) ---
        m_tilde_0 = bkd.array(rng.randn(N))
        l_tilde_diag = 1e-6
        L_tilde_0 = bkd.eye(N) * l_tilde_diag

        kernel0 = LinearKernel(
            signal_variance=signal_var,
            signal_variance_bounds=(0.1, 10.0),
            nvars=nvars_x,
            bkd=bkd,
            fixed=True,
        )
        K_uu_0 = kernel0(X_train, X_train) + bkd.eye(N) * nugget
        L_uu_0 = bkd.cholesky(K_uu_0)

        # mu_0(X) = alpha_0.T @ m_tilde_0 where alpha_0 = L_uu_0^{-1} K_u0X
        alpha_0 = bkd.solve_triangular(
            L_uu_0,
            kernel0(X_train, X_train),
            lower=True,
        )
        mu_0_X = alpha_0.T @ m_tilde_0

        # --- Layer 1's augmented input: [X, mu_0(X)] ---
        h0_dim = 1
        nvars_layer1 = nvars_x + h0_dim
        X_aug = bkd.vstack([X_train, bkd.reshape(mu_0_X, (1, N))])

        # --- Compute layer 1's Titsias optimum for fixed X_aug ---
        kernel1_ref = LinearKernel(
            signal_variance=signal_var,
            signal_variance_bounds=(0.1, 10.0),
            nvars=nvars_layer1,
            bkd=bkd,
            fixed=True,
        )
        K_uu_1 = kernel1_ref(X_aug, X_aug) + bkd.eye(N) * nugget
        L_uu_1 = bkd.cholesky(K_uu_1)
        m_star_1, L_star_1 = titsias_optimal_whitened_q_u(
            K_uu_1,
            kernel1_ref(X_aug, X_aug),
            y_train[0, :],
            bkd.asarray([noise_var]),
            L_uu_1,
            bkd,
        )

        # --- Build optimal DGP (all params frozen) and eval neg_elbo ---
        def _build_frozen_layer0():
            k = LinearKernel(
                signal_variance=signal_var,
                signal_variance_bounds=(0.1, 10.0),
                nvars=nvars_x,
                bkd=bkd,
                fixed=True,
            )
            ip = InducingPoints(
                nvars=nvars_x,
                num_inducing=N,
                bkd=bkd,
                inducing_locations=X_train,
                inducing_bounds=(-10.0, 10.0),
            )
            vd = GaussianVariationalDistribution(N, bkd, m_tilde_0, L_tilde_0)
            layer = DGPLayer(
                k,
                ZeroMean(bkd),
                ip,
                vd,
                bkd,
                likelihood=None,
                nugget=nugget,
            )
            k.hyp_list().set_all_inactive()
            ip.hyp_list().set_all_inactive()
            vd.hyp_list().set_all_inactive()
            return layer

        def _build_layer1(m_tilde, L_tilde, freeze_vd=False):
            k = LinearKernel(
                signal_variance=signal_var,
                signal_variance_bounds=(0.1, 10.0),
                nvars=nvars_layer1,
                bkd=bkd,
                fixed=True,
            )
            ip = InducingPoints(
                nvars=nvars_layer1,
                num_inducing=N,
                bkd=bkd,
                inducing_locations=X_aug,
                inducing_bounds=(-10.0, 10.0),
            )
            vd = GaussianVariationalDistribution(N, bkd, m_tilde, L_tilde)
            lik = GaussianLikelihood(noise_std, (1e-8, 1.0), bkd)
            layer = DGPLayer(
                k,
                ZeroMean(bkd),
                ip,
                vd,
                bkd,
                likelihood=lik,
                nugget=nugget,
            )
            k.hyp_list().set_all_inactive()
            ip.hyp_list().set_all_inactive()
            lik.hyp_list().set_all_inactive()
            if freeze_vd:
                vd.hyp_list().set_all_inactive()
            return layer

        dag = nx.DiGraph()
        dag.add_edge(0, 1)

        layer0_opt = _build_frozen_layer0()
        layer1_opt = _build_layer1(m_star_1, L_star_1, freeze_vd=True)
        prop_opt = LayerPropagator(bkd, rule=TensorProductGHRule(order=7))
        dgp_opt = DeepGaussianProcess(
            dag,
            {0: layer0_opt, 1: layer1_opt},
            prop_opt,
            bkd,
        )
        loss_opt = DGPELBOLoss(
            dgp_opt,
            {1: (X_train, y_train)},
            n_propagation=49,
        )
        optimal_neg_elbo = float(
            bkd.to_numpy(loss_opt(dgp_opt.hyp_list().get_active_values()))[0, 0]
        )

        # --- Build fresh DGP: layer 0 FROZEN (same state), layer 1 at prior ---
        layer0_init = _build_frozen_layer0()
        layer1_init = _build_layer1(None, None, freeze_vd=False)
        prop_init = LayerPropagator(bkd, rule=TensorProductGHRule(order=7))
        dgp_init = DeepGaussianProcess(
            dag,
            {0: layer0_init, 1: layer1_init},
            prop_init,
            bkd,
        )

        chained_opt = Chained(
            BackendAdam(bkd, lr=1e-2, maxiter=500),
            ScipyLBFGSB(BackendCoordinates(bkd), maxiter=100),
        )
        fitter = DGPMaximumLikelihoodFitter(
            bkd,
            optimizer=chained_opt,
            n_propagation=49,
        )
        result = fitter.fit(dgp_init, {1: (X_train, y_train)})

        fitted_neg_elbo = float(
            bkd.to_numpy(result.neg_log_marginal_likelihood())[0, 0]
        )

        assert abs(fitted_neg_elbo - optimal_neg_elbo) < 0.05, (
            f"Adam->L-BFGS-B did not reach layer-1 Titsias optimum: "
            f"fitted = {fitted_neg_elbo:.6f}, "
            f"optimal = {optimal_neg_elbo:.6f}, "
            f"gap = {fitted_neg_elbo - optimal_neg_elbo:.6f} nats"
        )

    def test_two_layer_fit_reproducible_under_fixed_seed(self, torch_bkd):
        """Two identical fits with the same RNG seed produce
        bit-identical fitted parameters."""
        from pyapprox.surrogates.gaussianprocess.deep.quadrature import (
            MonteCarloRule,
        )

        bkd = torch_bkd
        rng_data = np.random.RandomState(42)
        X_train = bkd.array(rng_data.randn(1, 8))
        y_train = bkd.array(np.sin(rng_data.randn(1, 8)))
        data = {1: (X_train, y_train)}

        def build_and_fit(rng_seed: int) -> np.ndarray:
            np.random.seed(rng_seed)
            mc_rule = MonteCarloRule(rng=np.random.default_rng(rng_seed))

            dag = nx.DiGraph()
            dag.add_edge(0, 1)
            layer0 = _make_layer(
                bkd,
                nvars=1,
                num_inducing=3,
                with_likelihood=False,
                fixed=False,
                seed=99,
            )
            layer1 = _make_layer(
                bkd,
                nvars=2,
                num_inducing=3,
                fixed=False,
                seed=100,
            )
            prop = LayerPropagator(bkd, rule=mc_rule)
            dgp = DeepGaussianProcess(
                dag,
                {0: layer0, 1: layer1},
                prop,
                bkd,
            )

            optimizer = BackendAdam(bkd, lr=1e-2, maxiter=200)
            fitter = DGPMaximumLikelihoodFitter(
                bkd,
                optimizer=optimizer,
                n_propagation=1,
            )
            fitter.fit(dgp, data)
            return bkd.to_numpy(dgp.hyp_list().get_values()).copy()

        params_1 = build_and_fit(rng_seed=42)
        params_2 = build_and_fit(rng_seed=42)

        np.testing.assert_array_equal(
            params_1,
            params_2,
            err_msg=(
                "Two fits with same seed produced different parameters. "
                "Possible causes: hidden global RNG, torch nondeterminism, "
                "state leaking between fitter calls."
            ),
        )


def _single_layer_fit(
    bkd: Backend[Array],
) -> Tuple[DeepGaussianProcess[Array], Dict[Hashable, Tuple[Array, Array]]]:
    """A one-layer deep GP and its sin(x) data at 10 points, built afresh
    so each fit starts from the same hyperparameters."""
    dag = nx.DiGraph()
    dag.add_node(0)
    layer = _make_layer(bkd, nvars=1, num_inducing=4, seed=10)
    dgp = DeepGaussianProcess(dag, {0: layer}, LayerPropagator(bkd), bkd)
    X = bkd.array(np.random.RandomState(0).randn(1, 10))
    return dgp, {0: (X, bkd.sin(X))}


class TestDGPFittersOptimizer:
    """The injected run, and the default when none is injected."""

    def test_default_is_adam(self, torch_bkd: Backend[Array]) -> None:
        for fitter in (
            DGPMaximumLikelihoodFitter(torch_bkd),
            MFDGPSequentialFitter(torch_bkd),
        ):
            assert fitter.optimizer() is None
            assert isinstance(fitter.default_optimizer(), BackendAdam)

    def test_one_optimizer_serves_every_fit(self, torch_bkd: Backend[Array]) -> None:
        """The optimizer holds no per-fit state: two fits through one
        fitter, from the same start and seed, reach the same values."""
        fitter = DGPMaximumLikelihoodFitter(
            torch_bkd,
            optimizer=BackendAdam(torch_bkd, lr=1e-2, maxiter=50),
            n_propagation=1,
        )
        fits = []
        for _ in range(2):
            np.random.seed(7)
            fits.append(fitter.fit(*_single_layer_fit(torch_bkd)))
        torch_bkd.assert_allclose(
            fits[1].optimized_hyperparameters(),
            fits[0].optimized_hyperparameters(),
            rtol=1e-12,
        )
        opt_result = fits[0].optimization_result()
        assert opt_result is not None and opt_result.success()

    def test_sequential_fitter_runs_the_injected_optimizer(
        self, torch_bkd: Backend[Array]
    ) -> None:
        """Every layer is tuned by the one injected run: with a single
        step allowed, the fit stays near the start."""
        dgp, data = _single_layer_fit(torch_bkd)
        start = torch_bkd.array(dgp.hyp_list().get_active_values())
        one_step = MFDGPSequentialFitter(
            torch_bkd, optimizer=BackendAdam(torch_bkd, lr=1e-2, maxiter=1)
        ).fit(dgp, data)
        # Adam's first step moves each coordinate by at most lr.
        step = one_step.optimized_hyperparameters() - start
        assert torch_bkd.to_bool(torch_bkd.all(torch_bkd.abs(step) <= 1e-2 + 1e-12))

    def test_refuses_a_non_optimizer(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="GPHyperparameterOptimizerProtocol"):
            DGPMaximumLikelihoodFitter(numpy_bkd, optimizer=object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="GPHyperparameterOptimizerProtocol"):
            MFDGPSequentialFitter(numpy_bkd, optimizer=object())  # type: ignore[arg-type]
