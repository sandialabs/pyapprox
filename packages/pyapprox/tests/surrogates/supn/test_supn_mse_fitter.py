"""Tests for SUPN MSE fitter.

Tests validate end-to-end fitting convergence and accuracy.
"""

from typing import Tuple

import numpy as np
import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
from pyapprox.optimization.minimize.chained.chained import Chained
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import ScipyTrustConstr
from pyapprox.surrogates.supn import create_supn
from pyapprox.surrogates.supn.fitters.mse_fitter import SUPNMSEFitter
from pyapprox.surrogates.supn.losses import SUPNMSELoss
from pyapprox.surrogates.supn.supn import SUPN
from pyapprox.util.backends.protocols import Array, Backend


class TestSUPNMSEFitter:
    """Tests for SUPNMSEFitter."""

    @pytest.fixture(autouse=True)
    def _seed(self) -> None:
        np.random.seed(42)

    def test_rejects_non_supn(self, bkd: Backend[Array]) -> None:
        """Test that fitter raises TypeError for non-SUPN."""
        fitter = SUPNMSEFitter(bkd)
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, 10)))
        values = bkd.asarray(np.random.randn(1, 10))

        with pytest.raises(TypeError, match="SUPNMSEFitter only works with SUPN"):
            fitter.fit("not_a_supn", samples, values)  # type: ignore[arg-type]

    def test_shape_validation_samples(self, bkd: Backend[Array]) -> None:
        """Test ValueError for wrong sample dimension."""
        supn = create_supn(nvars=2, width=3, max_level=2, bkd=bkd)
        fitter = SUPNMSEFitter(bkd)
        samples = bkd.asarray(np.random.uniform(-1, 1, (3, 10)))
        values = bkd.asarray(np.random.randn(1, 10))

        with pytest.raises(ValueError, match="samples has 3 variables"):
            fitter.fit(supn, samples, values)

    def test_shape_validation_values(self, bkd: Backend[Array]) -> None:
        """Test ValueError for wrong value dimension."""
        supn = create_supn(nvars=2, width=3, max_level=2, bkd=bkd)
        fitter = SUPNMSEFitter(bkd)
        samples = bkd.asarray(np.random.uniform(-1, 1, (2, 10)))
        values = bkd.asarray(np.random.randn(3, 10))

        with pytest.raises(ValueError, match="values has 3 QoIs"):
            fitter.fit(supn, samples, values)

    def test_fits_own_output(self, bkd: Backend[Array]) -> None:
        """Test SUPN can fit its own output (exact recovery)."""
        supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
        true_params = bkd.asarray(np.random.randn(supn.nparams()))
        supn_true = supn.with_params(true_params)

        nsamples = 50
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, nsamples)))
        values = supn_true(samples)

        # Start from different initial params
        supn_init = supn.with_params(bkd.asarray(np.random.randn(supn.nparams()) * 0.1))

        fitter = SUPNMSEFitter(bkd)
        result = fitter.fit(supn_init, samples, values)

        assert result.final_loss() < 1e-10

    def test_fit_sin(self, bkd: Backend[Array]) -> None:
        """Test fitting sin(pi*x) on [-1, 1]."""
        supn = create_supn(nvars=1, width=5, max_level=4, bkd=bkd)

        nsamples = 50
        x = np.random.uniform(-1, 1, (1, nsamples))
        samples = bkd.asarray(x)
        values = bkd.asarray(np.sin(np.pi * x))

        fitter = SUPNMSEFitter(bkd)
        fitter.set_optimizer(ScipyTrustConstr(BackendCoordinates(bkd), maxiter=2000))
        result = fitter.fit(supn, samples, values)

        assert result.final_loss() < 1e-6

        # Check on test points
        x_test = np.linspace(-1, 1, 30).reshape(1, -1)
        test_samples = bkd.asarray(x_test)
        test_values = bkd.asarray(np.sin(np.pi * x_test))
        pred = result(test_samples)
        bkd.assert_allclose(pred, test_values, atol=1e-2)

    def test_fit_2d(self, bkd: Backend[Array]) -> None:
        """Test fitting exp(x1-0.7)*sin(1.3*x2) on [-1,1]^2."""
        supn = create_supn(nvars=2, width=8, max_level=3, bkd=bkd)

        nsamples = 100
        x = np.random.uniform(-1, 1, (2, nsamples))
        samples = bkd.asarray(x)
        values = bkd.asarray(np.exp(x[0:1] - 0.7) * np.sin(1.3 * x[1:2]))

        fitter = SUPNMSEFitter(bkd)
        fitter.set_optimizer(ScipyTrustConstr(BackendCoordinates(bkd), maxiter=3000))
        result = fitter.fit(supn, samples, values)

        assert result.final_loss() < 1e-4

    def test_fit_multi_qoi(self, bkd: Backend[Array]) -> None:
        """Test fitting with nqoi > 1."""
        nqoi = 2
        supn = create_supn(nvars=1, width=4, max_level=3, bkd=bkd, nqoi=nqoi)

        nsamples = 50
        x = np.random.uniform(-1, 1, (1, nsamples))
        samples = bkd.asarray(x)
        values = bkd.asarray(
            np.vstack(
                [
                    np.sin(np.pi * x),
                    np.cos(np.pi * x),
                ]
            )
        )

        fitter = SUPNMSEFitter(bkd)
        fitter.set_optimizer(ScipyTrustConstr(BackendCoordinates(bkd), maxiter=2000))
        result = fitter.fit(supn, samples, values)

        assert result.final_loss() < 1e-4

    def test_result_properties(self, bkd: Backend[Array]) -> None:
        """Test SUPNFitterResult properties."""
        supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
        nsamples = 30
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, nsamples)))
        values = bkd.asarray(np.random.randn(1, nsamples))

        fitter = SUPNMSEFitter(bkd)
        result = fitter.fit(supn, samples, values)

        assert result.surrogate() is not None
        assert result.params().shape == (supn.nparams(),)
        assert isinstance(result.final_loss(), float)
        assert isinstance(result.converged(), bool)
        assert result.optimizer_result() is not None

    def test_1d_values_auto_reshape(self, bkd: Backend[Array]) -> None:
        """Test that 1D values array is automatically reshaped."""
        supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
        nsamples = 20
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, nsamples)))
        values = bkd.asarray(np.random.randn(nsamples))  # 1D

        fitter = SUPNMSEFitter(bkd)
        result = fitter.fit(supn, samples, values)
        assert result.surrogate() is not None

    def test_custom_optimizer(self, bkd: Backend[Array]) -> None:
        """Test setting a custom optimizer."""
        supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
        nsamples = 20
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, nsamples)))
        values = bkd.asarray(np.random.randn(1, nsamples))

        fitter = SUPNMSEFitter(bkd)
        optimizer = ScipyTrustConstr(BackendCoordinates(bkd), maxiter=50)
        fitter.set_optimizer(optimizer)
        assert fitter.optimizer() is optimizer

        result = fitter.fit(supn, samples, values)
        assert result.surrogate() is not None

    def test_immutability(self, bkd: Backend[Array]) -> None:
        """Test that fitting does not modify the original SUPN."""
        supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
        original_params = supn._flatten_params()

        nsamples = 20
        samples = bkd.asarray(np.random.uniform(-1, 1, (1, nsamples)))
        values = bkd.asarray(np.random.randn(1, nsamples))

        fitter = SUPNMSEFitter(bkd)
        fitter.fit(supn, samples, values)

        bkd.assert_allclose(supn._flatten_params(), original_params)


def _own_output(bkd: Backend[Array]) -> Tuple[SUPN[Array], Array, Array]:
    """A SUPN started near zero, and samples and values of another SUPN
    of the same shape, so the fit can reach zero loss."""
    # The draws of test_fits_own_output, which the default fits to < 1e-10.
    rng = np.random.RandomState(42)
    supn = create_supn(nvars=1, width=2, max_level=2, bkd=bkd)
    target = supn.with_params(bkd.asarray(rng.randn(supn.nparams())))
    samples = bkd.asarray(rng.uniform(-1, 1, (1, 50)))
    start = supn.with_params(bkd.asarray(rng.randn(supn.nparams()) * 0.1))
    return start, samples, target(samples)


class TestSUPNMSEFitterOptimizers:
    def test_default_recovers_a_supn_from_its_own_output(
        self, bkd: Backend[Array]
    ) -> None:
        """The default (Adam then trust-constr) fits the output of another
        SUPN of the same shape to loss below 1e-10, and reproduces it at
        30 points off the training set (atol 1e-4)."""
        start, samples, values = _own_output(bkd)
        fitter = SUPNMSEFitter(bkd)
        assert isinstance(fitter.default_optimizer(), Chained)
        result = fitter.fit(start, samples, values)
        assert result.final_loss() < 1e-10
        rng = np.random.RandomState(42)
        target = start.with_params(bkd.asarray(rng.randn(start.nparams())))
        test_samples = bkd.asarray(np.linspace(-0.95, 0.95, 30)[None, :])
        bkd.assert_allclose(result(test_samples), target(test_samples), atol=1e-4)

    def test_loss_derivatives(self, bkd: Backend[Array]) -> None:
        """The gradient and HVP the fitter hands the optimizer pass
        DerivativeChecker (error ratio at most 1e-6)."""
        start, samples, values = _own_output(bkd)
        loss = SUPNMSELoss(start, samples, values, bkd)
        checker = DerivativeChecker(loss)
        params = bkd.reshape(start._flatten_params(), (-1, 1))
        errors = checker.check_derivatives(params, relative=True, verbosity=0)
        assert len(errors) == 2
        for error in errors:
            assert bkd.to_float(checker.error_ratio(error)) <= 1e-6

    def test_injected_rol_with_the_papers_parameters(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        """Adam then ROL's truncated CG reduces the loss; turning the secant
        preconditioner off changes the run, so ROL reads the key (it
        ignored the old lowercase "secant"). On this fit the preconditioned
        run stops on the step tolerance at loss 2.9e-4 (532 iterations) and
        the unpreconditioned one converges at 6.0e-6 (543): both stop at the
        paper's 5e-5 tolerances, well above the default's 5.5e-12."""
        pytest.importorskip("pyrol")
        from pyapprox.optimization.minimize.rol.rol_solver import BackendRolSolver
        from pyapprox.surrogates.supn.fitters.rol_parameters import (
            supn_paper_rol_parameter_list,
        )

        bkd = numpy_bkd
        start, samples, values = _own_output(bkd)
        losses = []
        for preconditioned in (True, False):
            params = supn_paper_rol_parameter_list()
            params["General"]["Output Level"] = 0
            params["General"]["Secant"]["Use as Preconditioner"] = preconditioned
            fitter = SUPNMSEFitter(bkd)
            fitter.set_optimizer(
                Chained(
                    BackendAdam(bkd, lr=1e-3, maxiter=500),
                    BackendRolSolver(bkd, parameters=params),
                )
            )
            result = fitter.fit(start, samples, values)
            losses.append(result.final_loss())
        assert max(losses) < 1e-3 and losses[0] != losses[1]

    def test_refuses_a_non_optimizer(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="SUPNOptimizerProtocol"):
            SUPNMSEFitter(numpy_bkd).set_optimizer("not an optimizer")  # type: ignore[arg-type]
