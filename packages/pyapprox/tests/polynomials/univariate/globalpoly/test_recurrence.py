"""Tests for injected recurrences and the growing coefficient store."""

import math
import pickle
from typing import Callable, Generic, List, Optional, Tuple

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
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    DiscreteNumericOrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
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
    v = bkd.asarray
    return [
        JacobiRecurrence(v(1.5), v(-0.5), bkd),
        JacobiRecurrence(v(1.5), v(-0.5), bkd, False),
        HermiteRecurrence(bkd, v(0.0)),
        HermiteRecurrence(bkd, v(0.5), False),
        LaguerreRecurrence(bkd, v(1.3)),
        KrawtchoukRecurrence(bkd, 12, v(0.3)),
        HahnRecurrence(bkd, 12, v(2.0), v(3.0)),
        CharlierRecurrence(bkd, v(2.5)),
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
    """Each named class beside its recurrence, per ``_NAMED_NAMES``.

    The named classes take floats and the recurrences the same values as
    arrays.
    """
    v = bkd.asarray
    return [
        (LegendrePolynomial1D(bkd), JacobiRecurrence(v(0.0), v(0.0), bkd)),
        (
            JacobiPolynomial1D(1.0, 2.0, bkd),
            JacobiRecurrence(v(1.0), v(2.0), bkd),
        ),
        (HermitePolynomial1D(bkd), HermiteRecurrence(bkd, v(0.0))),
        (LaguerrePolynomial1D(bkd, 1.3), LaguerreRecurrence(bkd, v(1.3))),
        (
            KrawtchoukPolynomial1D(bkd, 12, 0.3),
            KrawtchoukRecurrence(bkd, 12, v(0.3)),
        ),
        (
            HahnPolynomial1D(bkd, 12, 2.0, 3.0),
            HahnRecurrence(bkd, 12, v(2.0), v(3.0)),
        ),
        (CharlierPolynomial1D(bkd, 2.5), CharlierRecurrence(bkd, v(2.5))),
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

    def max_nterms(self) -> Optional[int]:
        return None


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

    def max_nterms(self) -> Optional[int]:
        return self._inner.max_nterms()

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

    def max_nterms(self) -> Optional[int]:
        return None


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


_MAX_NTERMS = [None, None, None, None, None, 13, 13, None, 13]


class TestMaxNterms:
    """A measure on m points supports exactly m orthonormal polynomials."""

    @pytest.mark.parametrize(
        "index", range(len(_RECURRENCE_NAMES)), ids=_RECURRENCE_NAMES
    )
    def test_max_nterms_is_support_size(
        self, numpy_bkd: Backend[Array], index: int
    ) -> None:
        # Krawtchouk(12, p) and Hahn(N=12) live on {0, ..., 12}; discrete
        # Chebyshev(13) on {0, ..., 12}; the others on infinitely many points
        recurrence = _recurrences(numpy_bkd)[index]
        expected = _MAX_NTERMS[index]
        assert recurrence.max_nterms() == expected
        assert OrthonormalPolynomial1D(recurrence).max_nterms() == expected

    def test_stieltjes_max_nterms_is_number_of_masses(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        poly = DiscreteNumericOrthonormalPolynomial1D(
            bkd, bkd.asarray([0.0, 1.0, 2.0, 3.0, 4.0]), bkd.ones((5,))
        )
        assert poly.max_nterms() == 5

    @pytest.mark.parametrize(
        "index", [5, 6, 8], ids=["krawtchouk", "hahn", "discrete_chebyshev"]
    )
    def test_set_nterms_up_to_limit_then_past_it_raises(
        self, bkd: Backend[Array], index: int
    ) -> None:
        poly = OrthonormalPolynomial1D(_recurrences(bkd)[index])
        poly.set_nterms(13)
        assert poly.nterms() == 13
        with pytest.raises(ValueError, match="nterms=14 exceeds max_nterms=13"):
            poly.set_nterms(14)
        # The failed call leaves the polynomial as it was
        assert poly.nterms() == 13

    def test_full_gauss_rule_is_the_measure_and_one_more_raises(
        self, bkd: Backend[Array]
    ) -> None:
        # The 6-point Gauss rule of Binomial(5, 0.3) is the distribution:
        # nodes {0, ..., 5}, weights C(5, k) 0.3^k 0.7^(5 - k)
        poly = KrawtchoukPolynomial1D(bkd, 5, 0.3)
        poly.set_nterms(6)
        points, weights = poly.gauss_quadrature_rule(6)
        masses = [math.comb(5, k) * 0.3**k * 0.7 ** (5 - k) for k in range(6)]
        bkd.assert_allclose(
            points, bkd.asarray([[float(k) for k in range(6)]]), atol=1e-12
        )
        bkd.assert_allclose(weights[:, 0], bkd.asarray(masses), rtol=1e-12)
        with pytest.raises(ValueError, match="nterms=7 exceeds max_nterms=6"):
            poly.set_nterms(7)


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
        counting = _CountingRecurrence(HermiteRecurrence(bkd, bkd.asarray(0.0)))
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
        poly = OrthonormalPolynomial1D(
            JacobiRecurrence(bkd.asarray(1.0), bkd.asarray(2.0), bkd, False)
        )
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


def _rows_flat(recurrence: RecurrenceProtocol[Array], nterms: int) -> Array:
    """The rows as a vector (a_0, b_0, a_1, b_1, ...)."""
    return recurrence.bkd().reshape(recurrence.extend(None, nterms), (-1,))


def _central_differences(
    fun: Callable[[Array], Array], params: Array, bkd: Backend[Array]
) -> Array:
    """Central finite-difference Jacobian of ``fun`` at 1-D ``params``."""
    step = 1e-6
    columns = []
    for ii in range(params.shape[0]):
        unit = bkd.asarray([1.0 if jj == ii else 0.0 for jj in range(params.shape[0])])
        columns.append(
            (fun(params + step * unit) - fun(params - step * unit)) / (2.0 * step)
        )
    return bkd.stack(columns, axis=1)


def _interleave(a: List[float], b: List[float], bkd: Backend[Array]) -> Array:
    """Column (a_0, b_0, a_1, b_1, ...) of shape (2 n, 1)."""
    return bkd.reshape(bkd.stack([bkd.asarray(a), bkd.asarray(b)], axis=1), (-1, 1))


class TestDifferentiableParameters:
    """Gradients flow from the recurrence parameters through the rows."""

    def test_krawtchouk_rows_match_closed_form(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        n_trials, p, nterms = 12, 0.3, 8

        def rows(params: Array) -> Array:
            return _rows_flat(KrawtchoukRecurrence(bkd, n_trials, params[0]), nterms)

        # a_k = p (n - k) + k (1 - p); b_k = sqrt(p (1 - p) k (n - k + 1))
        da = [float(n_trials - 2 * k) for k in range(nterms)]
        db = [0.0] + [
            (1 - 2 * p)
            * k
            * (n_trials - k + 1)
            / (2 * math.sqrt(p * (1 - p) * k * (n_trials - k + 1)))
            for k in range(1, nterms)
        ]
        bkd.assert_allclose(
            bkd.jacobian(rows, bkd.asarray([p])),
            _interleave(da, db, bkd),
            rtol=1e-12,
        )

    def test_charlier_rows_match_closed_form(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        mu, nterms = 2.5, 8

        def rows(params: Array) -> Array:
            return _rows_flat(CharlierRecurrence(bkd, params[0]), nterms)

        # a_k = mu + k; b_k = sqrt(mu k)
        da = [1.0] * nterms
        db = [0.0] + [math.sqrt(k / mu) / 2 for k in range(1, nterms)]
        bkd.assert_allclose(
            bkd.jacobian(rows, bkd.asarray([mu])),
            _interleave(da, db, bkd),
            rtol=1e-12,
        )

    def test_laguerre_rows_match_closed_form(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        rho, nterms = 1.3, 8

        def rows(params: Array) -> Array:
            return _rows_flat(LaguerreRecurrence(bkd, params[0]), nterms)

        # a_n = 2 n + 1 + rho; b_0 = 1; b_n = sqrt(n (n + rho))
        da = [1.0] * nterms
        db = [0.0] + [n / (2 * math.sqrt(n * (n + rho))) for n in range(1, nterms)]
        bkd.assert_allclose(
            bkd.jacobian(rows, bkd.asarray([rho])),
            _interleave(da, db, bkd),
            rtol=1e-12,
        )

    @pytest.mark.parametrize("probability", [True, False])
    def test_jacobi_rows_match_finite_differences(
        self, autodiff_bkd: AutodiffBackend[Array], probability: bool
    ) -> None:
        bkd = autodiff_bkd

        def rows(params: Array) -> Array:
            recurrence = JacobiRecurrence(params[0], params[1], bkd, probability)
            return _rows_flat(recurrence, 8)

        params = bkd.asarray([1.5, -0.5])
        bkd.assert_allclose(
            bkd.jacobian(rows, params),
            _central_differences(rows, params, bkd),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_hermite_rows_match_finite_differences(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd

        def rows(params: Array) -> Array:
            return _rows_flat(HermiteRecurrence(bkd, params[0], False), 8)

        params = bkd.asarray([0.5])
        bkd.assert_allclose(
            bkd.jacobian(rows, params),
            _central_differences(rows, params, bkd),
            rtol=1e-6,
            atol=1e-8,
        )

    @pytest.mark.parametrize("alpha, beta", [(2.0, 3.0), (-13.0, -21.0)])
    def test_hahn_rows_match_finite_differences(
        self, autodiff_bkd: AutodiffBackend[Array], alpha: float, beta: float
    ) -> None:
        # (2, 3): beta-binomial; (-13, -21): hypergeometric, 12 draws from
        # 32 items holding 12 successes
        bkd = autodiff_bkd

        def rows(params: Array) -> Array:
            return _rows_flat(HahnRecurrence(bkd, 12, params[0], params[1]), 10)

        params = bkd.asarray([alpha, beta])
        bkd.assert_allclose(
            bkd.jacobian(rows, params),
            _central_differences(rows, params, bkd),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_gauss_rule_matches_finite_differences(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd

        def rule(params: Array) -> Array:
            poly = OrthonormalPolynomial1D(
                JacobiRecurrence(params[0], bkd.asarray(1.0), bkd)
            )
            poly.set_nterms(5)
            points, weights = poly.gauss_quadrature_rule(5)
            return bkd.concatenate([points[0], weights[:, 0]])

        params = bkd.asarray([0.5])
        bkd.assert_allclose(
            bkd.jacobian(rule, params),
            _central_differences(rule, params, bkd),
            rtol=1e-6,
            atol=1e-8,
        )


class TestParameterRanges:
    def test_out_of_range_parameters_raise_at_construction(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        v = bkd.asarray
        with pytest.raises(ValueError, match="alpha and beta must be > -1"):
            JacobiRecurrence(v(-1.0), v(0.0), bkd)
        with pytest.raises(ValueError, match="rho must be > -1/2"):
            HermiteRecurrence(bkd, v(-0.5))
        with pytest.raises(ValueError, match="rho must be > -1"):
            LaguerreRecurrence(bkd, v(-1.0))
        for p in (0.0, 1.0):
            with pytest.raises(ValueError, match="p must be in"):
                KrawtchoukRecurrence(bkd, 5, v(p))
        with pytest.raises(ValueError, match="mu must be > 0"):
            CharlierRecurrence(bkd, v(0.0))
