"""The bounded marginals outside their support.

Below the support the CDF is 0 and above it 1; the PDF is 0 and the log
PDF -inf outside it; every derivative of those constants is zero. Each
case is checked against scipy at points below, at, inside and above the
support, and with torch, points outside must leave the gradients of the
points inside exactly as they would be without them.
"""

import math
import warnings
from typing import Any, Callable, List, Tuple

import numpy as np
import pytest
from scipy import stats

from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.gamma import GammaMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

_Factory = Callable[[Backend[Any]], Any]

# name, marginal, scipy reference, points (below, at, inside, at, above),
# indices of the points strictly outside, and of those strictly inside.
CASES: List[Tuple[str, _Factory, Any, List[float], List[int], List[int]]] = [
    (
        "gamma",
        lambda bkd: GammaMarginal(2.0, 1.5, bkd),
        stats.gamma(2.0, scale=1.5),
        [-2.0, -1e-12, 0.0, 0.5, 2.0],
        [0, 1],
        [3, 4],
    ),
    (
        "beta",
        lambda bkd: BetaMarginal(2.0, 3.0, bkd, lb=1.0, ub=4.0),
        stats.beta(2.0, 3.0, loc=1.0, scale=3.0),
        [0.0, 1.0, 2.5, 4.0, 5.0],
        [0, 4],
        [2],
    ),
    (
        "uniform",
        lambda bkd: UniformMarginal(1.0, 4.0, bkd),
        stats.uniform(1.0, 3.0),
        [0.0, 1.0, 2.5, 4.0, 5.0],
        [0, 4],
        [2],
    ),
]
IDS = [case[0] for case in CASES]


@pytest.mark.parametrize("name,make,reference,points,outside,inside", CASES, ids=IDS)
class TestOutsideTheSupport:
    def test_values_match_scipy(
        self,
        bkd: Backend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        points: List[float],
        outside: List[int],
        inside: List[int],
    ) -> None:
        marginal = make(bkd)
        x = bkd.asarray([points])
        bkd.assert_allclose(
            marginal.cdf(x), bkd.asarray([reference.cdf(points)]), atol=1e-12
        )
        bkd.assert_allclose(
            marginal.pdf(x), bkd.asarray([reference.pdf(points)]), atol=1e-12
        )
        expected_log = bkd.asarray([reference.logpdf(np.asarray(points)[outside])])
        bkd.assert_allclose(marginal.logpdf(x)[:, outside], expected_log, rtol=0.0)

    def test_derivatives_vanish_outside(
        self,
        bkd: Backend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        points: List[float],
        outside: List[int],
        inside: List[int],
    ) -> None:
        marginal = make(bkd)
        x = bkd.asarray([[points[ii] for ii in outside + inside]])
        nout = len(outside)
        wrt_x = marginal.logpdf_jacobian(x)
        wrt_params = marginal.logpdf_jacobian_wrt_params(x)
        bkd.assert_allclose(wrt_x[:, :nout], bkd.zeros((1, nout)), atol=0.0)
        bkd.assert_allclose(
            wrt_params[:nout], bkd.zeros((nout, wrt_params.shape[1])), atol=0.0
        )
        assert bkd.to_bool(bkd.all(bkd.isfinite(wrt_x)))
        assert bkd.to_bool(bkd.all(bkd.isfinite(wrt_params)))

    def test_points_outside_leave_the_gradients_inside_unchanged(
        self,
        torch_bkd: Backend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        points: List[float],
        outside: List[int],
        inside: List[int],
    ) -> None:
        """No NaN from the excluded branch reaches the autograd graph."""
        import torch

        def gradient(indices: List[int]) -> Any:
            marginal = make(torch_bkd)
            hyp = marginal.hyp_list()
            values = hyp.get_values().clone().requires_grad_(True)
            hyp.set_values(values)
            x = torch_bkd.asarray([[points[ii] for ii in indices]])
            total = marginal.cdf(x).sum() + marginal.pdf(x).sum()
            (grad,) = torch.autograd.grad(total, values)
            return grad

        with_outside = gradient(outside + inside)
        assert bool(torch.isfinite(with_outside).all())
        torch_bkd.assert_allclose(with_outside, gradient(inside), rtol=1e-12)


# name, marginal, scipy reference, the support's end points, and the
# exponent there: below zero (infinite density), zero (finite, nonzero
# density) and above zero (zero density).
END_CASES: List[Tuple[str, _Factory, Any, List[float]]] = [
    (
        "gamma(0.5)",
        lambda bkd: GammaMarginal(0.5, 2.0, bkd),
        stats.gamma(0.5, scale=2.0),
        [0.0],
    ),
    (
        "gamma(1)",
        lambda bkd: GammaMarginal(1.0, 2.0, bkd),
        stats.gamma(1.0, scale=2.0),
        [0.0],
    ),
    (
        "gamma(3)",
        lambda bkd: GammaMarginal(3.0, 2.0, bkd),
        stats.gamma(3.0, scale=2.0),
        [0.0],
    ),
    (
        "beta(1, 3)",
        lambda bkd: BetaMarginal(1.0, 3.0, bkd, lb=1.0, ub=4.0),
        stats.beta(1.0, 3.0, loc=1.0, scale=3.0),
        [1.0, 4.0],
    ),
    (
        "beta(0.5, 0.5)",
        lambda bkd: BetaMarginal(0.5, 0.5, bkd, lb=1.0, ub=4.0),
        stats.beta(0.5, 0.5, loc=1.0, scale=3.0),
        [1.0, 4.0],
    ),
    (
        "beta(3, 1)",
        lambda bkd: BetaMarginal(3.0, 1.0, bkd, lb=1.0, ub=4.0),
        stats.beta(3.0, 1.0, loc=1.0, scale=3.0),
        [1.0, 4.0],
    ),
]
END_IDS = [case[0] for case in END_CASES]


@pytest.mark.parametrize("name,make,reference,ends", END_CASES, ids=END_IDS)
class TestAtTheSupportEnds:
    """At a support end every method returns its one-sided limit,
    without a warning and without NaN in any gradient."""

    def test_density_matches_scipy_without_warnings(
        self,
        numpy_bkd: Backend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        ends: List[float],
    ) -> None:
        marginal = make(numpy_bkd)
        x = numpy_bkd.asarray([ends])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pdf = marginal.pdf(x)
            logpdf = marginal.logpdf(x)
            jacobians = [
                marginal.logpdf_jacobian(x),
                marginal.pdf_jacobian(x),
                marginal.logpdf_jacobian_wrt_params(x),
            ]
        numpy_bkd.assert_allclose(
            pdf, numpy_bkd.asarray([reference.pdf(ends)]), rtol=1e-12, atol=1e-14
        )
        # log density 0 at an end of Beta(1, 3) on [1, 4]: absolute there
        numpy_bkd.assert_allclose(
            logpdf, numpy_bkd.asarray([reference.logpdf(ends)]), rtol=1e-12, atol=1e-14
        )
        for jacobian in jacobians:
            assert not bool(np.isnan(numpy_bkd.to_numpy(jacobian)).any())

    def test_derivatives_are_their_limits_from_inside(
        self,
        numpy_bkd: Backend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        ends: List[float],
    ) -> None:
        """Where the limit is finite, the derivative a hair inside the
        support converges to it; where infinite, it grows with that
        sign."""
        marginal = make(numpy_bkd)
        lower, upper = reference.support()
        for end in ends:
            inward = 1.0 if end == lower else -1.0
            at_end = numpy_bkd.asarray([[end]])
            for method in (marginal.logpdf_jacobian, marginal.pdf_jacobian):
                limit = float(numpy_bkd.to_numpy(method(at_end))[0, 0])
                near = [
                    float(
                        numpy_bkd.to_numpy(
                            method(numpy_bkd.asarray([[end + inward * h]]))
                        )[0, 0]
                    )
                    for h in (1e-6, 1e-9)
                ]
                if math.isfinite(limit):
                    assert abs(near[1] - limit) <= 1e-6 * max(1.0, abs(limit))
                else:
                    assert math.copysign(1.0, near[1]) == math.copysign(1.0, limit)
                    assert abs(near[1]) > abs(near[0])

    def test_end_points_leave_the_other_gradients_unchanged(
        self,
        autodiff_bkd: AutodiffBackend[Array],
        name: str,
        make: _Factory,
        reference: Any,
        ends: List[float],
    ) -> None:
        bkd = autodiff_bkd
        inside = [float(reference.ppf(0.3)), float(reference.ppf(0.7))]

        def jacobian(points: List[float]) -> Array:
            marginal = make(bkd)
            hyp = marginal.hyp_list()
            x = bkd.asarray([points])

            def logpdf_inside(params: Array) -> Array:
                hyp.set_values(params)
                values: Array = marginal.logpdf(x)
                return values[0, -2:]

            return bkd.jacobian(logpdf_inside, hyp.get_values())

        with_ends = jacobian(ends + inside)
        assert bkd.to_bool(bkd.all(bkd.isfinite(with_ends)))
        bkd.assert_allclose(with_ends, jacobian(inside), rtol=1e-12)
