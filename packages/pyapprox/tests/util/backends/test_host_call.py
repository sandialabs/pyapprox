"""``host_call`` evaluates a NumPy function as a constant.

The values are conformance rows; the zero derivative is checked here on
every backend the ``autodiff_bkd`` fixture covers, compilation and
``vmap`` on torch in ``test_host_call_torch.py``, and the JAX
transforms in ``test_backend_conformance_jax.py``.
"""

import numpy as np
import pytest
import scipy.special
from numpy.typing import NDArray

from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


def _not_elementwise(array: NDArray[np.float64]) -> NDArray[np.float64]:
    # Its result is not the argument's shape, so host_call refuses it.
    return np.asarray(np.sum(array))


class TestHostCall:
    def test_refuses_a_function_that_is_not_elementwise(
        self, bkd: Backend[Array]
    ) -> None:
        """A ValueError on NumPy and torch; on JAX the callback's error
        surfaces as JAX's runtime error (test_backend_conformance_jax.py)."""
        with pytest.raises(ValueError, match="elementwise"):
            bkd.host_call(_not_elementwise, bkd.asarray([[1.0, 2.0]]))

    def test_result_contributes_no_derivative(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """x + host_call(sin, x) has value x + sin(x) and Jacobian I."""
        bkd = autodiff_bkd
        point = bkd.asarray([0.5, -1.5, 2.0])

        def function(x: Array) -> Array:
            return x + bkd.host_call(np.sin, x)

        bkd.assert_allclose(function(point), point + bkd.sin(point), rtol=1e-15)
        bkd.assert_allclose(bkd.jacobian(function, point), bkd.eye(3))

    def test_attached_derivative(self, autodiff_bkd: AutodiffBackend[Array]) -> None:
        """A host quantile with the derivative of the backend CDF attached
        by one Newton step: the Gamma(k) quantile in p, whose derivative
        is 1 / pdf, from SciPy's value and the backend's log density."""
        bkd = autodiff_bkd
        shape = bkd.asarray([2.5, 2.5, 2.5])
        probs = bkd.asarray([0.1, 0.5, 0.9])

        def quantile(p: Array) -> Array:
            x = bkd.host_call(scipy.special.gammaincinv, shape, p)
            log_pdf = (shape - 1.0) * bkd.log(x) - x - bkd.gammaln(shape)
            # gammainc is the host's too: only p carries a derivative here.
            cdf = bkd.host_call(scipy.special.gammainc, shape, x)
            return x - (cdf - p) / bkd.exp(log_pdf)

        values = quantile(probs)
        log_pdf = (shape - 1.0) * bkd.log(values) - values - bkd.gammaln(shape)
        bkd.assert_allclose(
            bkd.jacobian(quantile, probs), bkd.diag(bkd.exp(-log_pdf)), rtol=1e-12
        )

    def test_keeps_the_input_dtype(self, autodiff_bkd: AutodiffBackend[Array]) -> None:
        bkd = autodiff_bkd
        point = bkd.asarray([0.25, 0.75])
        assert bkd.host_call(np.sin, point).dtype == point.dtype
