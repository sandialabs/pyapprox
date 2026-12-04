"""GaussianMarginal's CDF and quantile in the tails.

References: 50-digit mpmath values of Phi and Phi^{-1}.
"""

import math

from pyapprox.probability.univariate import GaussianMarginal
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


class TestGaussianTails:
    def test_cdf_lower_tail(self, bkd: Backend[Array]) -> None:
        """Phi(-8), Phi(-20) relative to 1e-13 (an erf form gives 0 past -8.3)."""
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        x = bkd.asarray([[1.0 - 16.0, 1.0 - 40.0]])
        expected = bkd.asarray([[6.2209605742717841235e-16, 2.7536241186062336951e-89]])
        bkd.assert_allclose(marginal.cdf(x), expected, rtol=1e-13)

    def test_invcdf_lower_tail(self, bkd: Backend[Array]) -> None:
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        x = marginal.invcdf(bkd.asarray([[1e-15, 2.7536241186062336951e-89]]))
        expected = bkd.asarray([[1.0 + 2.0 * -7.941345326170996781, 1.0 - 40.0]])
        bkd.assert_allclose(x, expected, rtol=1e-13)

    def test_ends(self, bkd: Backend[Array]) -> None:
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        bkd.assert_allclose(
            marginal.invcdf(bkd.asarray([[0.0, 1.0]])),
            bkd.asarray([[-math.inf, math.inf]]),
            rtol=0.0,
        )

    def test_cdf_derivative_is_pdf(self, torch_bkd: AutodiffBackend[Array]) -> None:
        """Autodiff dF/dx equals the density, deep in the lower tail."""
        bkd = torch_bkd
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        x = bkd.asarray([[-59.0, -15.0, 1.0, 9.0]])

        def cdf(flat: Array) -> Array:
            return bkd.flatten(marginal.cdf(bkd.reshape(flat, (1, 4))))

        grad = bkd.diag(bkd.jacobian(cdf, bkd.flatten(x)))
        bkd.assert_allclose(grad, bkd.flatten(marginal.pdf(x)), rtol=1e-12)
