"""Gradients of a D-vine's log density in its pair-copula parameters.

The vine feeds tree-1 h-functions into tree-2 densities, so a parameter
of a tree-1 copula reaches the log density along several paths. The
autodiff gradient through all of them must agree with finite
differences, including at a pair copula sitting at independence
(Frank at theta = 0) and at points within 1e-12 of the support ends.
"""

import pytest

from pyapprox.functions.autograd import WithAutogradJacobian
from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.function import FunctionFromCallable
from pyapprox.probability.copula.bivariate.clayton import ClaytonCopula
from pyapprox.probability.copula.bivariate.frank import FrankCopula
from pyapprox.probability.copula.bivariate.gaussian import (
    BivariateGaussianCopula,
)
from pyapprox.probability.copula.bivariate.gumbel import GumbelCopula
from pyapprox.probability.copula.bivariate.protocols import (
    BivariateCopulaProtocol,
)
from pyapprox.probability.copula.vine.dvine import DVineCopula
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array

# Columns: an interior point, a lower-tail point, an upper-tail point.
_POINTS = [
    [0.3, 1e-12, 0.9],
    [0.6, 0.2, 1.0 - 1e-12],
    [0.45, 3e-9, 0.7],
    [0.8, 0.5, 0.95],
]


def _mixed_vine(bkd: AutodiffBackend[Array]) -> DVineCopula[Array]:
    """A full 4-variable D-vine with every family, Frank at independence."""
    pair_copulas: dict[int, list[BivariateCopulaProtocol[Array]]] = {
        1: [
            ClaytonCopula(2.0, bkd),
            FrankCopula(-4.0, bkd),
            GumbelCopula(1.8, bkd),
        ],
        2: [BivariateGaussianCopula(0.4, bkd), FrankCopula(0.0, bkd)],
        3: [ClaytonCopula(0.7, bkd)],
    }
    return DVineCopula(pair_copulas, 4, 3, bkd)


def _logpdf_of_parameters(
    vine: DVineCopula[Array], bkd: AutodiffBackend[Array], u: Array
) -> WithAutogradJacobian[Array]:
    """Summed log density at ``u`` as a function of the vine's parameters,
    ``(nparams, nsamples)`` -> ``(1, nsamples)``."""
    nparams = vine.nparams()

    def one(params: Array) -> Array:
        vine.hyp_list().set_values(params)
        return bkd.reshape(bkd.sum(vine.logpdf(u)), (1,))

    def fun(samples: Array) -> Array:
        return bkd.stack(
            [one(samples[:, ii]) for ii in range(samples.shape[1])], axis=1
        )

    return WithAutogradJacobian(FunctionFromCallable(1, nparams, fun, bkd), bkd)


class TestDVineParameterGradients:
    @pytest.mark.parametrize("column", [0, 1, 2])
    def test_derivative_checker(
        self, torch_bkd: AutodiffBackend[Array], column: int
    ) -> None:
        bkd = torch_bkd
        vine = _mixed_vine(bkd)
        u = bkd.asarray(_POINTS)[:, column : column + 1]
        function = _logpdf_of_parameters(vine, bkd, u)
        params = bkd.reshape(vine.hyp_list().get_values(), (vine.nparams(), 1))
        checker = DerivativeChecker(function)
        # Forward differences give a V only about six decades deep here
        # (ratio 1.1e-6 at the interior point); central differences are
        # second order and clear the tolerance with margin.
        errors = checker.check_derivatives(params, central=True)
        assert float(checker.error_ratio(errors[0])) <= 1e-6

    def test_gradient_finite_and_nonzero(
        self, torch_bkd: AutodiffBackend[Array]
    ) -> None:
        """Every parameter moves the log density, the independent Frank
        pair in tree 2 included."""
        bkd = torch_bkd
        vine = _mixed_vine(bkd)
        function = _logpdf_of_parameters(vine, bkd, bkd.asarray(_POINTS))
        params = bkd.reshape(vine.hyp_list().get_values(), (vine.nparams(), 1))
        jacobian = function.derivatives().jacobian
        assert jacobian is not None
        grad = jacobian(params)
        assert grad.shape == (1, 6)
        assert bkd.to_bool(bkd.all(bkd.isfinite(grad)))
        assert bkd.to_bool(bkd.all(bkd.abs(grad) > 0.0))
