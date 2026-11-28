"""A Hessian held at one iterate: products through one point, reopened at
the same iterate when a later point has made it stale."""

import pytest

from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.point_hessian import PointHessian
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    QuadraticWithJacobian,
    Rosenbrock,
    VersionedObjective,
)


class TestPointHessian:
    def test_products_match_bundle(self, bkd: Backend[Array]) -> None:
        function = Rosenbrock(bkd, 3)
        x = bkd.asarray([[0.3], [-0.7], [1.2]])
        hessian = PointHessian(BackendObjective(function), x)
        vecs = bkd.asarray([[1.0, 0.0], [0.5, 2.0], [-1.0, 1.0]])
        expected = bkd.hstack(
            [function.hvp(x, vecs[:, 0:1]), function.hvp(x, vecs[:, 1:2])]
        )
        bkd.assert_allclose(hessian.apply(vecs), expected, rtol=1e-12)

    def test_reopens_stale_point(self, bkd: Backend[Array]) -> None:
        function = Rosenbrock(bkd, 3)
        objective = VersionedObjective(BackendObjective(function), bkd)
        x = bkd.asarray([[0.3], [-0.7], [1.2]])
        hessian = PointHessian(objective, x)
        vec = bkd.asarray([[1.0], [0.5], [-1.0]])
        first = hessian.apply(vec)
        # A trial point elsewhere moves the model.
        objective.at(bkd.asarray([[0.0], [0.0], [0.0]]), Needs())
        second = hessian.apply(vec)
        assert objective.reopens == 1
        bkd.assert_allclose(second, first, rtol=1e-12)
        bkd.assert_allclose(second, function.hvp(x, vec), rtol=1e-12)

    def test_current_point_is_not_reopened(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        objective = VersionedObjective(BackendObjective(Rosenbrock(bkd, 2)), bkd)
        hessian = PointHessian(objective, bkd.asarray([[0.3], [-0.7]]))
        for _ in range(3):
            hessian.apply(bkd.asarray([[1.0], [0.0]]))
        assert objective.reopens == 0

    def test_refuses_objective_without_hvp(self, numpy_bkd: Backend[Array]) -> None:
        objective = BackendObjective(QuadraticWithJacobian(numpy_bkd, [0.0, 0.0]))
        with pytest.raises(ValueError, match="no Hessian products"):
            PointHessian(objective, numpy_bkd.zeros((2, 1)))
