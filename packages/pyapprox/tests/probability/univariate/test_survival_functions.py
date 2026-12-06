"""Survival functions ``sf = 1 - cdf`` of the continuous marginals, and
their inverses ``isf``.

Each is computed directly, so it keeps its relative accuracy in the
upper tail, where ``1 - cdf`` would be rounding noise. References are
mpmath values at 60 digits.
"""

import math
from typing import Callable, List, Protocol, Tuple

import pytest
from scipy import stats

from pyapprox.probability.univariate import (
    BetaMarginal,
    GammaMarginal,
    GaussianMarginal,
    UniformMarginal,
)
from pyapprox.probability.univariate.sas_normal import SASNormalMarginal
from pyapprox.probability.univariate.scipy_continuous import ScipyContinuousMarginal
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


class _WithSurvival(Protocol[Array]):
    def cdf(self, samples: Array) -> Array: ...

    def sf(self, samples: Array) -> Array: ...

    def pdf(self, samples: Array) -> Array: ...


class TestUpperTail:
    """sf against mpmath where cdf rounds to 1."""

    @pytest.mark.parametrize(
        "shape, x, expected",
        [
            (0.5, 50.0, 1.5239706048321052132e-23),
            (20.0, 100.0, 3.7648935760014749677e-23),
            (2.0, 700.0, 6.9116332571755993706e-302),
        ],
    )
    def test_gamma(
        self, bkd: Backend[Array], shape: float, x: float, expected: float
    ) -> None:
        marginal = GammaMarginal(shape, 1.0, bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[x]])), bkd.asarray([[expected]]), rtol=1e-12
        )

    @pytest.mark.parametrize(
        "a, b, x, expected",
        [
            (2.0, 30.0, 0.9, 2.7999999999999814149e-29),
            (0.5, 0.5, 0.999, 0.020135041633377499917),
            (5.0, 2.0, 0.5, 0.890625),
        ],
    )
    def test_beta(
        self, bkd: Backend[Array], a: float, b: float, x: float, expected: float
    ) -> None:
        marginal = BetaMarginal(a, b, bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[x]])), bkd.asarray([[expected]]), rtol=1e-12
        )

    def test_gaussian(self, bkd: Backend[Array]) -> None:
        """Phi(-20) at x = mean + 20 stdev."""
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[41.0]])),
            bkd.asarray([[2.7536241186062336951e-89]]),
            rtol=1e-13,
        )

    def test_uniform(self, bkd: Backend[Array]) -> None:
        """2^-42 at 2^-40 below upper on a width-4 interval (exact)."""
        marginal = UniformMarginal(-1.0, 3.0, bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[3.0 - 2.0**-40]])),
            bkd.asarray([[2.0**-42]]),
            rtol=0.0,
        )

    def test_sas_normal(self, bkd: Backend[Array]) -> None:
        marginal = SASNormalMarginal(0.5, 2.0, 0.3, 0.8, bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[60.0]])),
            bkd.asarray([[1.3585437847679994113e-22]]),
            rtol=1e-12,
        )

    def test_scipy_wrapper(self, bkd: Backend[Array]) -> None:
        """Phi(-10) through the wrapped distribution's own sf."""
        marginal = ScipyContinuousMarginal(stats.norm(0.0, 1.0), bkd)
        bkd.assert_allclose(
            marginal.sf(bkd.asarray([[10.0]])),
            bkd.asarray([[7.6198530241605260659e-24]]),
            rtol=1e-13,
        )


class TestComplement:
    """sf + cdf = 1 where both are moderate, and sf at the support ends."""

    def test_all_marginals(self, bkd: Backend[Array]) -> None:
        cases: List[Tuple[_WithSurvival[Array], List[float]]] = [
            (GammaMarginal(2.0, 1.5, bkd), [0.0, 0.5, 3.0, 9.0]),
            (BetaMarginal(2.0, 5.0, bkd, lb=-1.0, ub=2.0), [-1.0, 0.0, 0.7, 2.0]),
            (GaussianMarginal(1.0, 2.0, bkd), [-3.0, 0.0, 1.0, 5.0]),
            (UniformMarginal(-1.0, 3.0, bkd), [-1.0, 0.0, 2.5, 3.0]),
            (SASNormalMarginal(0.5, 2.0, 0.3, 0.8, bkd), [-4.0, 0.0, 1.0, 6.0]),
            (ScipyContinuousMarginal(stats.gamma(2.0), bkd), [0.0, 0.5, 3.0, 9.0]),
        ]
        for marginal, points in cases:
            x = bkd.asarray([points])
            bkd.assert_allclose(
                marginal.sf(x) + marginal.cdf(x), bkd.ones((1, 4)), rtol=1e-14
            )


class TestDerivative:
    def test_sf_derivative_is_minus_pdf(
        self, torch_bkd: AutodiffBackend[Array]
    ) -> None:
        """Autodiff dS/dx = -f in the upper tail (Gamma, Beta, Gaussian)."""
        bkd = torch_bkd
        cases: List[Tuple[_WithSurvival[Array], List[float]]] = [
            (GammaMarginal(0.5, 1.0, bkd), [0.3, 5.0, 50.0]),
            (BetaMarginal(2.0, 30.0, bkd), [0.01, 0.3, 0.9]),
            (GaussianMarginal(1.0, 2.0, bkd), [0.0, 9.0, 41.0]),
        ]
        for marginal, points in cases:
            x = bkd.asarray([points])

            def sf_of(flat: Array) -> Array:
                return bkd.flatten(marginal.sf(bkd.reshape(flat, (1, 3))))

            grad = bkd.diag(bkd.jacobian(sf_of, bkd.flatten(x)))
            bkd.assert_allclose(grad, -bkd.flatten(marginal.pdf(x)), rtol=1e-11)


class _WithInverseSurvival(_WithSurvival[Array], Protocol[Array]):
    def isf(self, survival: Array) -> Array: ...


class TestInverseUpperTail:
    """isf at the mpmath survival values of TestUpperTail gives back x.

    The relative condition number of x in q is ``q / (x f(x))``, below 1
    at every point here, so the references' 20 digits bound the error.
    """

    @pytest.mark.parametrize(
        "shape, x, survival",
        [
            (0.5, 50.0, 1.5239706048321052132e-23),
            (20.0, 100.0, 3.7648935760014749677e-23),
            (2.0, 700.0, 6.9116332571755993706e-302),
        ],
    )
    def test_gamma(
        self, bkd: Backend[Array], shape: float, x: float, survival: float
    ) -> None:
        marginal = GammaMarginal(shape, 1.0, bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[survival]])), bkd.asarray([[x]]), rtol=1e-13
        )

    @pytest.mark.parametrize(
        "a, b, x, survival",
        [
            (2.0, 30.0, 0.9, 2.7999999999999814149e-29),
            (0.5, 0.5, 0.999, 0.020135041633377499917),
            (5.0, 2.0, 0.5, 0.890625),
        ],
    )
    def test_beta(
        self, bkd: Backend[Array], a: float, b: float, x: float, survival: float
    ) -> None:
        marginal = BetaMarginal(a, b, bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[survival]])), bkd.asarray([[x]]), rtol=1e-13
        )

    def test_gaussian(self, bkd: Backend[Array]) -> None:
        """mean + 20 stdev from Phi(-20)."""
        marginal = GaussianMarginal(1.0, 2.0, bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[2.7536241186062336951e-89]])),
            bkd.asarray([[41.0]]),
            rtol=1e-14,
        )

    def test_uniform(self, bkd: Backend[Array]) -> None:
        """2^-40 below upper from 2^-42 on a width-4 interval (exact)."""
        marginal = UniformMarginal(-1.0, 3.0, bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[2.0**-42]])),
            bkd.asarray([[3.0 - 2.0**-40]]),
            rtol=0.0,
        )

    def test_sas_normal(self, bkd: Backend[Array]) -> None:
        marginal = SASNormalMarginal(0.5, 2.0, 0.3, 0.8, bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[1.3585437847679994113e-22]])),
            bkd.asarray([[60.0]]),
            rtol=1e-13,
        )

    def test_scipy_wrapper(self, bkd: Backend[Array]) -> None:
        marginal = ScipyContinuousMarginal(stats.norm(0.0, 1.0), bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[7.6198530241605260659e-24]])),
            bkd.asarray([[10.0]]),
            rtol=1e-14,
        )


class TestInverseSurvivalRoundTrip:
    """isf(sf(x)) = x at interior points; q = 1 and q = 0 give the ends.

    The points keep ``q / (x f(x))``, the relative condition number of
    ``x`` in ``q``, small: where ``q`` rounds close to 1 (Gamma(2) at
    x = 0.01, q = 1 - 2e-5) it reaches 2e4, and rounding ``q`` alone
    costs 5e-13 in ``x``. That region is ``invcdf``'s.
    """

    def test_all_marginals(self, bkd: Backend[Array]) -> None:
        cases: List[Tuple[_WithInverseSurvival[Array], List[float]]] = [
            (GammaMarginal(2.0, 1.5, bkd), [0.5, 1.0, 3.0, 40.0]),
            (BetaMarginal(2.0, 5.0, bkd, lb=-1.0, ub=2.0), [-0.5, 0.0, 0.7, 1.9]),
            (GaussianMarginal(1.0, 2.0, bkd), [-3.0, 0.0, 1.0, 5.0]),
            (UniformMarginal(-1.0, 3.0, bkd), [-0.5, 0.0, 2.5, 2.9]),
            (SASNormalMarginal(0.5, 2.0, 0.3, 0.8, bkd), [-4.0, 0.0, 1.0, 6.0]),
            (ScipyContinuousMarginal(stats.gamma(2.0), bkd), [0.5, 1.0, 3.0, 40.0]),
        ]
        for marginal, points in cases:
            x = bkd.asarray([points])
            # atol for the points at x = 0, which no relative tolerance meets
            bkd.assert_allclose(marginal.isf(marginal.sf(x)), x, rtol=1e-13, atol=1e-14)

    @pytest.mark.parametrize(
        "make, lower, upper",
        [
            (lambda bkd: GammaMarginal(2.0, 1.5, bkd), 0.0, math.inf),
            (lambda bkd: BetaMarginal(2.0, 5.0, bkd, lb=-1.0, ub=2.0), -1.0, 2.0),
            (lambda bkd: GaussianMarginal(1.0, 2.0, bkd), -math.inf, math.inf),
            (lambda bkd: UniformMarginal(-1.0, 3.0, bkd), -1.0, 3.0),
        ],
    )
    def test_ends(
        self,
        bkd: Backend[Array],
        make: Callable[[Backend[Array]], _WithInverseSurvival[Array]],
        lower: float,
        upper: float,
    ) -> None:
        marginal = make(bkd)
        bkd.assert_allclose(
            marginal.isf(bkd.asarray([[1.0, 0.0]])),
            bkd.asarray([[lower, upper]]),
            rtol=0.0,
        )


class TestInverseSurvivalDerivative:
    def test_isf_derivative_is_minus_reciprocal_pdf(
        self, torch_bkd: AutodiffBackend[Array]
    ) -> None:
        """Autodiff dx/dq = -1/f(x), deep in the upper tail included."""
        bkd = torch_bkd
        cases: List[Tuple[_WithInverseSurvival[Array], List[float]]] = [
            (GammaMarginal(0.5, 1.0, bkd), [0.9, 0.3, 1e-23]),
            (BetaMarginal(2.0, 30.0, bkd), [0.9, 0.3, 1e-28]),
            (GaussianMarginal(1.0, 2.0, bkd), [0.9, 0.3, 1e-80]),
            (SASNormalMarginal(0.5, 2.0, 0.3, 0.8, bkd), [0.9, 0.3, 1e-20]),
            (UniformMarginal(-1.0, 3.0, bkd), [0.9, 0.3, 1e-12]),
        ]
        for marginal, survival in cases:
            q = bkd.asarray([survival])

            def isf_of(flat: Array) -> Array:
                return bkd.flatten(marginal.isf(bkd.reshape(flat, (1, 3))))

            grad = bkd.diag(bkd.jacobian(isf_of, bkd.flatten(q)))
            pdf = bkd.flatten(marginal.pdf(marginal.isf(q)))
            bkd.assert_allclose(grad, -1.0 / pdf, rtol=1e-11)
