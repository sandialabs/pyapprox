"""The periodic random field's Fourier modes match the trigonometric basis.

The field evaluates its modes inline so that randomfields need not
depend on polynomials; this pins them to ``TrigonometricPolynomial1D``.
"""

import pytest

from pyapprox.polynomials.univariate.trigonometric import (
    TrigonometricPolynomial1D,
)
from pyapprox.randomfields.periodic_random_field import (
    PeriodicReiszGaussianRandomField,
)
from pyapprox.util.backends.protocols import Array, Backend


class TestPeriodicFieldModes:
    @pytest.mark.parametrize(
        "neigs, lb, ub", [(1, 0.0, 1.0), (4, -2.0, 3.0), (10, 0.5, 0.75)]
    )
    def test_modes_match_trigonometric_basis(
        self, bkd: Backend[Array], neigs: int, lb: float, ub: float
    ) -> None:
        bounds = bkd.asarray([lb, ub])
        field = PeriodicReiszGaussianRandomField(1.0, 1.0, 2.0, neigs, bounds, bkd)
        basis = TrigonometricPolynomial1D(bounds, bkd)
        basis.set_nterms(2 * neigs + 1)
        samples = bkd.linspace(lb - 0.3, ub + 0.3, 41)[None, :]
        modes = field.fourier_modes(samples)
        assert modes.shape == (41, 2 * neigs + 1)
        bkd.assert_allclose(modes, basis(samples), rtol=1e-14, atol=1e-14)
