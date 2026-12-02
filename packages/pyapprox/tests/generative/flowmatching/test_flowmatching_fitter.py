"""Tests for LeastSquaresFitter and OptimizerFitter."""

import copy
from typing import List, Union

import pytest

from pyapprox.generative.flowmatching.fitters.least_squares import (
    LeastSquaresFitter,
)
from pyapprox.generative.flowmatching.fitters.optimizer import (
    OptimizerFitter,
)
from pyapprox.generative.flowmatching.fitters.results import (
    FlowMatchingFitResult,
)
from pyapprox.generative.flowmatching.linear_path import LinearPath
from pyapprox.generative.flowmatching.quad_data import (
    FlowMatchingQuadData,
)
from pyapprox.multiindex import (
    compute_hyperbolic_indices,
)
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_lbfgsb import ScipyLBFGSB
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ScipyTrustConstr,
)
from pyapprox.probability import GaussianMarginal, UniformMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.util.backends.protocols import Array, Backend


def _make_vf(
    bkd: Backend[Array], d: int, degree: int, m: int = 0
) -> BasisExpansion[Array]:
    """Create a BasisExpansion VF with input_dim = 1+d+m, nqoi = d."""
    marginals: List[Union[UniformMarginal[Array], GaussianMarginal[Array]]] = [
        UniformMarginal(0.0, 1.0, bkd)
    ]
    marginals += [GaussianMarginal(0.0, 1.0, bkd)] * d
    marginals += [GaussianMarginal(0.0, 1.0, bkd)] * m
    bases_1d = create_bases_1d(marginals, bkd)
    nvars = 1 + d + m
    indices = compute_hyperbolic_indices(nvars, degree, 1.0, bkd)
    basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
    return BasisExpansion(basis, bkd, nqoi=d)


def _make_linear_quad_data(
    bkd: Backend[Array], d: int, ns: int, m: int = 0
) -> FlowMatchingQuadData[Array]:
    """Create quad data for a simple linear transport x0 -> x1 = x0 + 1."""
    import numpy as np

    np.random.seed(42)
    t_vals = np.linspace(0.05, 0.95, ns)
    t = bkd.array([t_vals.tolist()])  # (1, ns)
    x0_np = np.random.randn(d, ns)
    x0 = bkd.array(x0_np.tolist())
    x1 = bkd.array((x0_np + 1.0).tolist())
    weights = bkd.array([1.0 / ns] * ns)
    c = bkd.array(np.random.randn(m, ns).tolist()) if m > 0 else None
    return FlowMatchingQuadData(t, x0, x1, weights, bkd, c)


class TestLeastSquaresFitter:
    def test_linear_vf_recovery(self, bkd: Backend[Array]) -> None:
        """For linear transport x1=x0+1, degree-1 VF should recover exactly."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        fitter = LeastSquaresFitter(bkd)
        result = fitter.fit(vf, path, qd)

        assert isinstance(result, FlowMatchingFitResult)
        assert result.training_loss() < 1e-10

    def test_deep_clone_isolation(self, bkd: Backend[Array]) -> None:
        """Original VF should not be modified by fitting."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        orig_coef = copy.deepcopy(vf.get_coefficients())

        fitter = LeastSquaresFitter(bkd)
        result = fitter.fit(vf, path, qd)

        bkd.assert_allclose(vf.get_coefficients(), orig_coef, rtol=1e-12)

        fitted_vf = result.surrogate()
        assert isinstance(fitted_vf, BasisExpansion)
        fitted_coef = fitted_vf.get_coefficients()
        norm = bkd.to_float(bkd.sum(fitted_coef * fitted_coef))
        assert norm > 1e-6

    def test_surrogate_callable(self, bkd: Backend[Array]) -> None:
        """Result surrogate should be callable."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        fitter = LeastSquaresFitter(bkd)
        result = fitter.fit(vf, path, qd)

        test_input = bkd.array([[0.5], [0.0]])  # (2, 1) for (t, x)
        output = result(test_input)
        assert output.shape[0] == d
        assert output.shape[1] == 1

    def test_multidim(self, bkd: Backend[Array]) -> None:
        """Test with d=2."""
        d, ns = 2, 30
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        fitter = LeastSquaresFitter(bkd)
        result = fitter.fit(vf, path, qd)
        assert result.training_loss() < 1e-10

    def test_with_conditioning(self, bkd: Backend[Array]) -> None:
        """Test fitting with conditioning variables."""
        d, ns, m = 1, 20, 1
        vf = _make_vf(bkd, d, degree=1, m=m)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns, m=m)

        fitter = LeastSquaresFitter(bkd)
        result = fitter.fit(vf, path, qd)
        assert isinstance(result, FlowMatchingFitResult)
        assert result.training_loss() < 1e-8


class TestOptimizerFitter:
    def test_linear_vf_recovery(self, bkd: Backend[Array]) -> None:
        """Optimizer should converge to near-zero loss for linear transport."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        fitter = OptimizerFitter(bkd)
        result = fitter.fit(vf, path, qd)

        assert isinstance(result, FlowMatchingFitResult)
        assert result.training_loss() < 1e-6

    def test_deep_clone_isolation(self, bkd: Backend[Array]) -> None:
        """Original VF should not be modified."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        orig_coef = copy.deepcopy(vf.get_coefficients())

        fitter = OptimizerFitter(bkd)
        fitter.fit(vf, path, qd)

        bkd.assert_allclose(vf.get_coefficients(), orig_coef, rtol=1e-12)

    def test_lstsq_optimizer_agreement(self, bkd: Backend[Array]) -> None:
        """Both fitters should produce similar loss for linear transport."""
        d, ns = 1, 20
        vf = _make_vf(bkd, d, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, d, ns)

        lstsq_result = LeastSquaresFitter(bkd).fit(vf, path, qd)
        opt_result = OptimizerFitter(bkd).fit(vf, path, qd)

        assert lstsq_result.training_loss() < 1e-10
        assert opt_result.training_loss() < 1e-6


class TestOptimizerInjection:
    """An injected optimizer makes the fit; a non-optimizer is refused."""

    def test_an_injected_optimizer_recovers_the_linear_field(
        self, bkd: Backend[Array]
    ) -> None:
        """L-BFGS-B injected in place of the default trust-constr reaches
        the exact degree-1 field of x1 = x0 + 1 (loss below 1e-10)."""
        vf = _make_vf(bkd, 1, degree=1)
        path = LinearPath(bkd)
        qd = _make_linear_quad_data(bkd, 1, 20)
        lbfgsb: ScipyLBFGSB[Array, Array] = ScipyLBFGSB(
            BackendCoordinates(bkd), gtol=1e-12, ftol=1e-15
        )
        fitter: OptimizerFitter[Array] = OptimizerFitter(bkd, lbfgsb)
        assert fitter.optimizer() is lbfgsb
        assert fitter.fit(vf, path, qd).training_loss() < 1e-10

    def test_the_default_and_a_refusal(self, bkd: Backend[Array]) -> None:
        fitter: OptimizerFitter[Array] = OptimizerFitter(bkd)
        assert fitter.optimizer() is None
        assert isinstance(fitter.default_optimizer(), ScipyTrustConstr)
        with pytest.raises(TypeError, match="FlowMatchingOptimizerProtocol"):
            OptimizerFitter(bkd, 3.0)  # type: ignore[arg-type]
