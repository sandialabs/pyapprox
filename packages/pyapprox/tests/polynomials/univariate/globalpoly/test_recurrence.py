"""Tests for injected recurrences and the growing coefficient store."""

import math
import pickle
from typing import Generic, List, Optional, Tuple

import pytest

from pyapprox.polynomials.univariate.globalpoly.discrete import (
    CharlierPolynomial1D,
    CharlierRecurrence,
    DiscreteChebyshevPolynomial1D,
    DiscreteChebyshevRecurrence,
    HahnPolynomial1D,
    HahnRecurrence,
    KrawtchoukPolynomial1D,
    KrawtchoukRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.hermite import (
    HermitePolynomial1D,
    HermiteRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    JacobiPolynomial1D,
    JacobiRecurrence,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.laguerre import (
    LaguerrePolynomial1D,
    LaguerreRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend

_RECURRENCE_NAMES = [
    "jacobi",
    "jacobi_mass",
    "hermite",
    "hermite_rho",
    "laguerre",
    "krawtchouk",
    "hahn",
    "charlier",
    "discrete_chebyshev",
]


def _recurrences(bkd: Backend[Array]) -> List[RecurrenceProtocol[Array]]:
    """One recurrence per entry of ``_RECURRENCE_NAMES``, in order.

    Every discrete support has at least 13 points, so 10 rows are valid.
    """
    return [
        JacobiRecurrence(1.5, -0.5, bkd),
        JacobiRecurrence(1.5, -0.5, bkd, False),
        HermiteRecurrence(bkd),
        HermiteRecurrence(bkd, 0.5, False),
        LaguerreRecurrence(bkd, 1.3),
        KrawtchoukRecurrence(bkd, 12, 0.3),
        HahnRecurrence(bkd, 12, 2.0, 3.0),
        CharlierRecurrence(bkd, 2.5),
        DiscreteChebyshevRecurrence(bkd, 13),
    ]


_NAMED_NAMES = [
    "legendre",
    "jacobi",
    "hermite",
    "laguerre",
    "krawtchouk",
    "hahn",
    "charlier",
    "discrete_chebyshev",
]


def _named_pairs(
    bkd: Backend[Array],
) -> List[Tuple[OrthonormalPolynomial1D[Array], RecurrenceProtocol[Array]]]:
    """Each named class beside its recurrence, per ``_NAMED_NAMES``."""
    return [
        (LegendrePolynomial1D(bkd), JacobiRecurrence(0.0, 0.0, bkd)),
        (JacobiPolynomial1D(1.0, 2.0, bkd), JacobiRecurrence(1.0, 2.0, bkd)),
        (HermitePolynomial1D(bkd), HermiteRecurrence(bkd)),
        (LaguerrePolynomial1D(bkd, 1.3), LaguerreRecurrence(bkd, 1.3)),
        (
            KrawtchoukPolynomial1D(bkd, 12, 0.3),
            KrawtchoukRecurrence(bkd, 12, 0.3),
        ),
        (
            HahnPolynomial1D(bkd, 12, 2.0, 3.0),
            HahnRecurrence(bkd, 12, 2.0, 3.0),
        ),
        (CharlierPolynomial1D(bkd, 2.5), CharlierRecurrence(bkd, 2.5)),
        (
            DiscreteChebyshevPolynomial1D(bkd, 13),
            DiscreteChebyshevRecurrence(bkd, 13),
        ),
    ]


class _ShortRecurrence(Generic[Array]):
    """A faulty recurrence returning one row fewer than asked for."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        return self._bkd.ones((nterms - 1, 2))


class _CountingRecurrence(Generic[Array]):
    """Records the (rows held, rows asked for) of every ``extend`` call."""

    def __init__(self, inner: RecurrenceProtocol[Array]) -> None:
        self._inner = inner
        self._calls: List[Tuple[int, int]] = []

    def bkd(self) -> Backend[Array]:
        return self._inner.bkd()

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        self._calls.append((0 if ab is None else ab.shape[0], nterms))
        return self._inner.extend(ab, nterms)

    def calls(self) -> List[Tuple[int, int]]:
        return self._calls


class _ProbabilistsHermiteRecurrence(Generic[Array]):
    """A user-written recurrence: a_n = 0, b_0 = 1, b_n = sqrt(n)."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        b = [1.0] + [math.sqrt(n) for n in range(1, nterms)]
        return self._bkd.stack(
            [self._bkd.zeros((nterms,)), self._bkd.asarray(b)], axis=1
        )


@pytest.mark.parametrize("index", range(len(_RECURRENCE_NAMES)), ids=_RECURRENCE_NAMES)
class TestClosedFormRecurrences:
    def test_extend_matches_from_scratch_at_every_start(
        self, bkd: Backend[Array], index: int
    ) -> None:
        recurrence = _recurrences(bkd)[index]
        nterms = 10
        full = recurrence.extend(None, nterms)
        assert full.shape == (nterms, 2)
        for start in range(nterms + 1):
            head = recurrence.extend(None, start)
            bkd.assert_allclose(
                recurrence.extend(head, nterms), full, rtol=1e-15, atol=1e-15
            )

    def test_grow_in_steps_equals_at_once(
        self, bkd: Backend[Array], index: int
    ) -> None:
        recurrence = _recurrences(bkd)[index]
        ab = recurrence.extend(None, 3)
        ab = recurrence.extend(ab, 6)
        ab = recurrence.extend(ab, 10)
        bkd.assert_allclose(ab, recurrence.extend(None, 10), rtol=1e-15)

    def test_extend_within_rows_held_returns_leading_rows(
        self, bkd: Backend[Array], index: int
    ) -> None:
        recurrence = _recurrences(bkd)[index]
        ab = recurrence.extend(None, 6)
        bkd.assert_allclose(recurrence.extend(ab, 4), ab[:4])

    def test_satisfies_protocol_and_pickles(
        self, bkd: Backend[Array], index: int
    ) -> None:
        recurrence = _recurrences(bkd)[index]
        assert isinstance(recurrence, RecurrenceProtocol)
        restored = pickle.loads(pickle.dumps(recurrence))
        bkd.assert_allclose(
            restored.extend(None, 7), recurrence.extend(None, 7), rtol=1e-15
        )


@pytest.mark.parametrize("index", range(len(_NAMED_NAMES)), ids=_NAMED_NAMES)
def test_named_class_equals_concrete_polynomial(
    bkd: Backend[Array], index: int
) -> None:
    nterms = 6
    poly, recurrence = _named_pairs(bkd)[index]
    concrete = OrthonormalPolynomial1D(recurrence)
    poly.set_nterms(nterms)
    concrete.set_nterms(nterms)
    samples = bkd.asarray([[0.1, 0.7, 2.0, 5.0]])
    bkd.assert_allclose(
        poly.recursion_coefficients(), concrete.recursion_coefficients()
    )
    bkd.assert_allclose(poly(samples), concrete(samples))
    bkd.assert_allclose(poly.jacobian_batch(samples), concrete.jacobian_batch(samples))
    bkd.assert_allclose(poly.hessian_batch(samples), concrete.hessian_batch(samples))
    for got, expected in zip(
        poly.gauss_quadrature_rule(nterms), concrete.gauss_quadrature_rule(nterms)
    ):
        bkd.assert_allclose(got, expected)


class TestCoefficientStore:
    def test_shrink_then_grow_equals_fresh(self, bkd: Backend[Array]) -> None:
        poly = LegendrePolynomial1D(bkd)
        for nterms in (8, 3, 6):
            poly.set_nterms(nterms)
        fresh = LegendrePolynomial1D(bkd)
        fresh.set_nterms(6)
        assert poly.nterms() == 6
        bkd.assert_allclose(
            poly.recursion_coefficients(), fresh.recursion_coefficients()
        )
        samples = bkd.asarray([[-0.9, -0.2, 0.4, 1.0]])
        bkd.assert_allclose(poly(samples), fresh(samples))
        for got, expected in zip(
            poly.gauss_quadrature_rule(6), fresh.gauss_quadrature_rule(6)
        ):
            bkd.assert_allclose(got, expected)

    def test_recurrence_is_asked_only_for_new_rows(self, bkd: Backend[Array]) -> None:
        counting = _CountingRecurrence(HermiteRecurrence(bkd))
        poly = OrthonormalPolynomial1D(counting)
        poly.set_nterms(4)
        poly.set_nterms(2)
        poly.set_nterms(4)
        poly.set_nterms(3)
        assert counting.calls() == [(0, 4)]
        poly.set_nterms(7)
        assert counting.calls() == [(0, 4), (4, 7)]
        assert poly.recurrence() is counting

    def test_gauss_rule_needs_enough_terms(self, bkd: Backend[Array]) -> None:
        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(8)
        poly.set_nterms(3)
        with pytest.raises(ValueError, match="npoints=4 > nterms=3"):
            poly.gauss_quadrature_rule(4)

    def test_unset_polynomial_raises(self, bkd: Backend[Array]) -> None:
        poly = LegendrePolynomial1D(bkd)
        assert poly.nterms() == 0
        with pytest.raises(ValueError, match="Must set nterms"):
            poly.recursion_coefficients()

    def test_rejects_non_recurrence(self) -> None:
        with pytest.raises(TypeError, match="RecurrenceProtocol"):
            OrthonormalPolynomial1D("not a recurrence")  # type: ignore[arg-type]

    def test_rejects_recurrence_returning_wrong_shape(
        self, bkd: Backend[Array]
    ) -> None:
        poly = OrthonormalPolynomial1D(_ShortRecurrence(bkd))
        with pytest.raises(ValueError, match=r"expected \(4, 2\)"):
            poly.set_nterms(4)


class TestUserRecurrence:
    def test_values_are_normalized_probabilists_hermite(
        self, bkd: Backend[Array]
    ) -> None:
        poly = OrthonormalPolynomial1D(_ProbabilistsHermiteRecurrence(bkd))
        poly.set_nterms(4)
        x = bkd.asarray([-1.5, 0.0, 0.5, 2.0])
        # He_n(x) / sqrt(n!): 1, x, (x^2 - 1)/sqrt(2), (x^3 - 3x)/sqrt(6)
        expected = bkd.stack(
            [
                bkd.ones((4,)),
                x,
                (x**2 - 1.0) / math.sqrt(2.0),
                (x**3 - 3.0 * x) / math.sqrt(6.0),
            ],
            axis=1,
        )
        bkd.assert_allclose(poly(x[None, :]), expected, rtol=1e-14)

    def test_gauss_rule_is_three_point_gauss_hermite(self, bkd: Backend[Array]) -> None:
        poly = OrthonormalPolynomial1D(_ProbabilistsHermiteRecurrence(bkd))
        poly.set_nterms(3)
        points, weights = poly.gauss_quadrature_rule(3)
        root3 = math.sqrt(3.0)
        bkd.assert_allclose(points, bkd.asarray([[-root3, 0.0, root3]]), atol=1e-14)
        bkd.assert_allclose(
            weights, bkd.asarray([[1.0 / 6.0], [2.0 / 3.0], [1.0 / 6.0]]), rtol=1e-14
        )


class TestPickle:
    def test_polynomial_round_trip(self, bkd: Backend[Array]) -> None:
        poly = JacobiPolynomial1D(1.0, 2.0, bkd)
        poly.set_nterms(5)
        restored = pickle.loads(pickle.dumps(poly))
        samples = bkd.asarray([[-0.5, 0.25, 0.9]])
        bkd.assert_allclose(restored(samples), poly(samples), rtol=1e-15)
        restored.set_nterms(9)
        poly.set_nterms(9)
        bkd.assert_allclose(
            restored.recursion_coefficients(),
            poly.recursion_coefficients(),
            rtol=1e-15,
        )


class TestNonProbabilityMeasures:
    """Gauss weights sum to the mass of the unnormalized weight."""

    def test_jacobi_mass(self, bkd: Backend[Array]) -> None:
        # (1 - x)^1 (1 + x)^2 on [-1, 1] has mass 2^4 Gamma(2) Gamma(3)
        # / Gamma(5) = 4/3
        poly = OrthonormalPolynomial1D(JacobiRecurrence(1.0, 2.0, bkd, False))
        poly.set_nterms(4)
        _, weights = poly.gauss_quadrature_rule(4)
        bkd.assert_allclose(
            bkd.sum(weights, axis=0), bkd.asarray([4.0 / 3.0]), rtol=1e-14
        )

    def test_hermite_mass(self, bkd: Backend[Array]) -> None:
        # |x|^(2 rho) exp(-x^2) with rho = 1 has mass Gamma(3/2) = sqrt(pi)/2
        poly = HermitePolynomial1D(bkd, rho=1.0, prob_meas=False)
        poly.set_nterms(4)
        _, weights = poly.gauss_quadrature_rule(4)
        bkd.assert_allclose(
            bkd.sum(weights, axis=0),
            bkd.asarray([math.sqrt(math.pi) / 2.0]),
            rtol=1e-14,
        )
