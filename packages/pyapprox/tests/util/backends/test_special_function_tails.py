"""Special functions where their values are tiny, against SciPy with no
absolute tolerance.

The conformance table compares within an absolute tolerance as well as
a relative one, which passes a tail rounded to zero: torch's own
``ndtr`` returns 0 at -10, where the value is 7.6e-24. These cases check
the relative error alone. JAX runs the same cases in
``test_backend_conformance_jax.py``.
"""

import math

import pytest

from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.backend_conformance import TAIL_CASES, TailCase, check_tail


@pytest.mark.parametrize("case", TAIL_CASES, ids=lambda case: case.method)
def test_tail_matches_scipy(bkd: Backend[Array], case: TailCase) -> None:
    check_tail(bkd, case)


def test_ndtr_derivative_in_the_tail(autodiff_bkd: AutodiffBackend[Array]) -> None:
    """d ndtr / dx is the standard normal density, to 1e-13 relative
    where it is 7.7e-23 (x = -10) and 5.5e-88 (x = -20)."""
    bkd = autodiff_bkd
    point = bkd.asarray([-20.0, -10.0, 0.5])
    density = bkd.exp(-0.5 * point**2) / math.sqrt(2.0 * math.pi)
    bkd.assert_allclose(
        bkd.jacobian(bkd.ndtr, point), bkd.diag(density), rtol=1e-13, atol=0.0
    )
