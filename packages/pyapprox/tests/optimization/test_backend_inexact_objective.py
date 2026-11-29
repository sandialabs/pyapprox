"""Tests of BackendInexactObjective and its points."""

import pytest

from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_inexact_objective import BackendInexactObjective
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    InexactQuadratic,
    QuadraticWithJacobian,
)

CENTER = [1.0, -0.5]


class TestBackendInexactObjective:
    def test_value_and_gradient_to_the_tolerance(self, bkd: Backend[Array]) -> None:
        quadratic = InexactQuadratic(bkd, CENTER)
        x = bkd.asarray([[0.2], [0.3]])
        point = BackendInexactObjective(quadratic).at_inexact(x)
        exact_value = quadratic(x)
        exact_gradient = quadratic.jacobian(x).T
        error = InexactQuadratic.error(1e-3)
        wave = bkd.cos(5.0 * bkd.sum(x, axis=0))[None, :]
        bkd.assert_allclose(point.value(1e-3), exact_value + error * wave, rtol=1e-12)
        bkd.assert_allclose(
            point.gradient(1e-3), exact_gradient + error / (2.0 * 2**0.5), rtol=1e-12
        )

    def test_reuses_a_tighter_result(self, numpy_bkd: Backend[Array]) -> None:
        """A request at a looser tolerance reuses the value computed to a
        tighter one; a tighter request computes it again."""
        bkd = numpy_bkd
        quadratic = InexactQuadratic(bkd, CENTER)
        point = BackendInexactObjective(quadratic).at_inexact(bkd.zeros((2, 1)))
        tight = point.value(1e-4)
        bkd.assert_allclose(point.value(1e-2), tight, rtol=0.0, atol=0.0)
        point.value(1e-6)
        assert quadratic.value_tols == [1e-4, 1e-6]
        point.gradient(1e-3)
        point.gradient(1e-1)
        point.gradient(1e-5)
        assert quadratic.gradient_tols == [1e-3, 1e-5]

    def test_point_copies_its_iterate(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        x = bkd.zeros((2, 1))
        point = BackendInexactObjective(InexactQuadratic(bkd, CENTER)).at_inexact(x)
        assert point.x() is not x and point.is_current()
        bkd.assert_allclose(point.x(), x)

    def test_exact_points_are_the_objectives_own(self, bkd: Backend[Array]) -> None:
        quadratic = InexactQuadratic(bkd, CENTER)
        objective = BackendInexactObjective(quadratic)
        x = bkd.asarray([[0.2], [0.3]])
        point = objective.at(x, Needs(gradient=True))
        bkd.assert_allclose(point.value(), quadratic(x), rtol=1e-12)
        bkd.assert_allclose(point.gradient(), quadratic.jacobian(x).T, rtol=1e-12)
        assert quadratic.value_tols == [] and objective.capabilities().gradient
        assert objective.space().descriptor().size == 2

    def test_gradient_without_a_suite_jacobian(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        objective = BackendInexactObjective(
            InexactQuadratic(bkd, CENTER, with_jacobian=False)
        )
        assert not objective.inexact_gradient()
        with pytest.raises(ValueError, match="no jacobian"):
            objective.at_inexact(bkd.zeros((2, 1))).gradient(1e-3)

    def test_refuses_an_objective_without_a_suite(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="no inexact suite"):
            BackendInexactObjective(QuadraticWithJacobian(numpy_bkd, CENTER))

    def test_refuses_a_wrongly_shaped_iterate(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        objective = BackendInexactObjective(InexactQuadratic(bkd, CENTER))
        with pytest.raises(ValueError):
            objective.at_inexact(bkd.zeros((2,)))
