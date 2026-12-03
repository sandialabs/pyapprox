"""Tests for the Stieltjes recurrence of an infinite integer measure.

Every case with a closed form is compared with it: Poisson is Charlier,
the negative binomial is Meixner. The truncation is never chosen by the
test.
"""

import math
import pickle
from typing import Any, Generic, List

import pytest
from scipy import stats

from pyapprox.polynomials.univariate.globalpoly.discrete import CharlierRecurrence
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    DiscreteLatticeMeasureProtocol,
    LatticeStieltjesRecurrence,
    NonConvergentRecurrenceError,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend


class _ScipyLattice(Generic[Array]):
    """A SciPy discrete distribution as a lattice measure."""

    def __init__(self, rv: Any, bkd: Backend[Array]) -> None:
        self._rv = rv
        self._bkd = bkd

    def pmf(self, samples: Array) -> Array:
        values = self._rv.pmf(self._bkd.to_numpy(samples[0]))
        return self._bkd.reshape(self._bkd.asarray(values), (1, -1))

    def interval(self, alpha: float) -> Array:
        ends = self._rv.support() if alpha >= 1.0 else self._rv.interval(alpha)
        return self._bkd.asarray([[float(ends[0]), float(ends[1])]])


def _meixner_rows(
    nterms: int, beta: float, c: float, shift: float, bkd: Backend[Array]
) -> Array:
    """Orthonormal Meixner rows, the measure shifted by ``shift``.

    a_n = (n + (n + beta) c) / (1 - c), b_0 = 1,
    b_n = sqrt(n (n + beta - 1) c) / (1 - c).
    """
    a: List[float] = [shift + (n + (n + beta) * c) / (1 - c) for n in range(nterms)]
    b: List[float] = [1.0] + [
        math.sqrt(n * (n + beta - 1) * c) / (1 - c) for n in range(1, nterms)
    ]
    return bkd.stack([bkd.asarray(a), bkd.asarray(b)], axis=1)


class TestLatticeStieltjesRecurrence:
    def test_poisson_equals_charlier(self, bkd: Backend[Array]) -> None:
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.poisson(4.0), bkd), bkd
        )
        bkd.assert_allclose(
            recurrence.extend(None, 10),
            CharlierRecurrence(bkd, bkd.asarray(4.0)).extend(None, 10),
            rtol=1e-12,
            atol=1e-13,
        )

    @pytest.mark.parametrize("beta, p", [(3.0, 0.4), (0.5, 0.7)])
    def test_negative_binomial_equals_meixner(
        self, bkd: Backend[Array], beta: float, p: float
    ) -> None:
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.nbinom(beta, p), bkd), bkd
        )
        bkd.assert_allclose(
            recurrence.extend(None, 8),
            _meixner_rows(8, beta, 1.0 - p, 0.0, bkd),
            rtol=1e-12,
            atol=1e-13,
        )

    def test_geometric_is_shifted_meixner(self, bkd: Backend[Array]) -> None:
        """SciPy's geom(p) lives on {1, 2, ...}: nbinom(1, p) plus one."""
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.geom(0.3), bkd), bkd
        )
        bkd.assert_allclose(
            recurrence.extend(None, 6),
            _meixner_rows(6, 1.0, 0.7, 1.0, bkd),
            rtol=1e-12,
            atol=1e-13,
        )

    def test_extending_held_rows_equals_from_scratch(self, bkd: Backend[Array]) -> None:
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.nbinom(3.0, 0.4), bkd), bkd
        )
        grown = recurrence.extend(recurrence.extend(None, 3), 8)
        bkd.assert_allclose(grown, recurrence.extend(None, 8), rtol=1e-12)
        bkd.assert_allclose(recurrence.extend(grown, 4), grown[:4])

    def test_algebraic_tail_raises(self, numpy_bkd: Backend[Array]) -> None:
        """Zipf(2.5)'s mean exists, but its tail sum shrinks like K^(-1/2)
        in the window end K, so even a_0 cannot settle to 1e-12."""
        bkd = numpy_bkd
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.zipf(2.5), bkd), bkd
        )
        with pytest.raises(NonConvergentRecurrenceError, match="did not settle"):
            recurrence.extend(None, 1)

    def test_polynomial_is_unbounded_and_pickles(self, bkd: Backend[Array]) -> None:
        recurrence = LatticeStieltjesRecurrence(
            _ScipyLattice(stats.poisson(4.0), bkd), bkd
        )
        assert isinstance(recurrence, RecurrenceProtocol)
        assert isinstance(
            _ScipyLattice(stats.poisson(4.0), bkd), DiscreteLatticeMeasureProtocol
        )
        poly = OrthonormalPolynomial1D(recurrence)
        assert poly.max_nterms() is None
        poly.set_nterms(5)
        restored = pickle.loads(pickle.dumps(poly))
        bkd.assert_allclose(
            restored.recursion_coefficients(), poly.recursion_coefficients()
        )

    def test_rejects_finite_support_and_non_measures(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="StieltjesRecurrence"):
            LatticeStieltjesRecurrence(_ScipyLattice(stats.binom(5, 0.3), bkd), bkd)
        with pytest.raises(TypeError, match="DiscreteLatticeMeasureProtocol"):
            LatticeStieltjesRecurrence("not a measure", bkd)  # type: ignore[arg-type]
