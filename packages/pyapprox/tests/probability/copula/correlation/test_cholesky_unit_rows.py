"""The unit-row Cholesky parameterization of a correlation matrix.

Row i of L is ``(x_i1, ..., x_i,i-1, 1) / sqrt(1 + sum_j x_ij^2)``, so
every real parameter value is a valid correlation matrix: the floor the
diagonal ``sqrt(1 - sum L_ij^2)`` needed (and the zero gradient past it)
is gone.
"""

import numpy as np
import pytest

from pyapprox.functions.autograd import WithAutogradJacobian
from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.function import FunctionFromCallable
from pyapprox.probability.copula.correlation.cholesky import (
    CholeskyCorrelationParameterization,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

# x values far past where the old diagonal sqrt(1 - sum L^2) was floored
# (any |L_ij| row with squares summing past 1).
_LARGE = [3.0, -2.0, 40.0, 0.5, -7.0, 1e3]


def _parameterization(
    values: list[float], bkd: Backend[Array]
) -> CholeskyCorrelationParameterization[Array]:
    """A 4-variable parameterization with its x set to ``values``."""
    corr = CholeskyCorrelationParameterization(bkd.zeros((6,)), 4, bkd)
    corr.hyp_list().set_values(bkd.asarray(values))
    return corr


class TestValidForEveryParameter:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_unit_diagonal_and_positive_definite(
        self, bkd: Backend[Array], seed: int
    ) -> None:
        values = list(np.random.default_rng(seed).normal(scale=5.0, size=6))
        for x in (values, _LARGE):
            sigma = _parameterization(x, bkd).correlation_matrix()
            bkd.assert_allclose(bkd.get_diagonal(sigma), bkd.ones((4,)), rtol=1e-15)
            eigenvalues = np.linalg.eigvalsh(bkd.to_numpy(sigma))
            assert eigenvalues.min() > 0.0, eigenvalues

    def test_log_det_matches_matrix(self, bkd: Backend[Array]) -> None:
        """Against slogdet of the formed matrix, at parameters where it is
        well conditioned (at _LARGE, Sigma is near singular and slogdet
        itself loses 3e-8; log_det never forms Sigma)."""
        corr = _parameterization([0.3, -1.2, 0.5, 2.0, 0.4, -0.6], bkd)
        _, expected = np.linalg.slogdet(bkd.to_numpy(corr.correlation_matrix()))
        bkd.assert_allclose(
            bkd.reshape(corr.log_det(), (1,)), bkd.asarray([expected]), rtol=1e-12
        )


class TestConstruction:
    def test_round_trip_from_correlation_matrix(self, bkd: Backend[Array]) -> None:
        """The constructor takes L's strict lower elements and gives Sigma
        back; the stored parameters are L_ij / L_ii."""
        sigma = np.array(
            [
                [1.0, 0.8, 0.3, -0.2],
                [0.8, 1.0, 0.5, 0.1],
                [0.3, 0.5, 1.0, 0.4],
                [-0.2, 0.1, 0.4, 1.0],
            ]
        )
        lower = np.linalg.cholesky(sigma)
        rows, cols = np.tril_indices(4, k=-1)
        corr = CholeskyCorrelationParameterization(
            bkd.asarray(lower[rows, cols]), 4, bkd
        )
        bkd.assert_allclose(corr.correlation_matrix(), bkd.asarray(sigma), rtol=1e-14)
        expected_ratios = lower[rows, cols] / lower[rows, rows]
        bkd.assert_allclose(
            corr.hyp_list().get_values(), bkd.asarray(expected_ratios), rtol=1e-14
        )

    def test_row_without_positive_diagonal_refused(self, bkd: Backend[Array]) -> None:
        """Row 2 = (0.8, 0.7): squares sum to 1.13, so L_22 cannot exist."""
        with pytest.raises(ValueError, match="row 2"):
            CholeskyCorrelationParameterization(bkd.asarray([0.5, 0.8, 0.7]), 3, bkd)


def _of_parameters(
    corr: CholeskyCorrelationParameterization[Array],
    bkd: AutodiffBackend[Array],
    quantity: str,
    z: Array,
) -> WithAutogradJacobian[Array]:
    """``log_det`` or ``quad_form`` as a function of x, ``(6, nsamples)``
    -> ``(nqoi, nsamples)``, with its Jacobian from autodiff."""
    nqoi = 1 if quantity == "log_det" else z.shape[1]

    def one(flat: Array) -> Array:
        corr.hyp_list().set_values(flat)
        if quantity == "log_det":
            return bkd.reshape(corr.log_det(), (1,))
        return corr.quad_form(z)

    def fun(samples: Array) -> Array:
        return bkd.stack(
            [one(samples[:, ii]) for ii in range(samples.shape[1])], axis=1
        )

    return WithAutogradJacobian(FunctionFromCallable(nqoi, 6, fun, bkd), bkd)


class TestGradients:
    def test_log_det_gradient_closed_form(
        self, torch_bkd: AutodiffBackend[Array]
    ) -> None:
        """d log|Sigma| / dx_ij = -2 x_ij / (1 + sum_k x_ik^2), finite and
        nonzero at x far past the old floor."""
        bkd = torch_bkd
        corr = _parameterization(_LARGE, bkd)

        def log_det(flat: Array) -> Array:
            corr.hyp_list().set_values(flat)
            return bkd.reshape(corr.log_det(), (1,))

        grad = bkd.flatten(bkd.jacobian(log_det, bkd.asarray(_LARGE)))
        x = np.array(_LARGE)
        norms = np.repeat(
            [1 + x[0] ** 2, 1 + x[1:3] @ x[1:3], 1 + x[3:] @ x[3:]], [1, 2, 3]
        )
        bkd.assert_allclose(grad, bkd.asarray(-2.0 * x / norms), rtol=1e-12)

    @pytest.mark.parametrize("quantity", ["log_det", "quad_form"])
    @pytest.mark.parametrize(
        "values", [[0.3, -0.2, 0.5, 0.1, 0.4, -0.6], _LARGE[:5] + [2.0]]
    )
    def test_derivative_checker(
        self,
        torch_bkd: AutodiffBackend[Array],
        quantity: str,
        values: list[float],
    ) -> None:
        bkd = torch_bkd
        corr = _parameterization(values, bkd)
        z = bkd.asarray(np.random.default_rng(4).normal(size=(4, 3)))
        function = _of_parameters(corr, bkd, quantity, z)
        checker = DerivativeChecker(function)
        sample = bkd.asarray([values]).T
        weights = None if quantity == "log_det" else bkd.ones((1, 3))
        errors = checker.check_derivatives(sample, weights=weights)
        assert float(checker.error_ratio(errors[0])) <= 1e-6
