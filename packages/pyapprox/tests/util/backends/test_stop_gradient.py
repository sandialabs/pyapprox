"""``stop_gradient`` keeps the value and drops the derivative.

The value is a conformance row; the derivative is checked here on every
backend the ``autodiff_bkd`` fixture covers (JAX in
``test_backend_conformance_jax.py``).
"""

from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array


class TestStopGradient:
    def test_stopped_term_contributes_no_derivative(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """x + stop_gradient(x)^2 has value x + x^2 and Jacobian I."""
        bkd = autodiff_bkd
        point = bkd.asarray([0.5, -1.5, 2.0])

        def function(x: Array) -> Array:
            return x + bkd.stop_gradient(x) ** 2

        bkd.assert_allclose(function(point), point + point**2)
        bkd.assert_allclose(bkd.jacobian(function, point), bkd.eye(3))

    def test_attached_derivative_pattern(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """v + (s - stop_gradient(s)) has the value v and the derivative
        of s: here v = sin(x) computed elsewhere, s = sin(x)."""
        bkd = autodiff_bkd
        point = bkd.asarray([0.3, 1.1])
        value = bkd.asarray([0.25, 0.75])

        def function(x: Array) -> Array:
            surrogate = bkd.sin(x)
            return value + (surrogate - bkd.stop_gradient(surrogate))

        bkd.assert_allclose(function(point), value)
        bkd.assert_allclose(
            bkd.jacobian(function, point), bkd.diag(bkd.cos(point)), rtol=1e-14
        )
