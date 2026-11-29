"""ScipyLBFGSB over points: today's optima, one point per SciPy ``fun``
call, the library's iterates passed to callbacks, and its refusals."""

from functools import partial

import pytest

from pyapprox.functions.needs import Needs
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.lbfgsb import LBFGSBOptimizer
from pyapprox.optimization.minimize.scipy.scipy_lbfgsb import ScipyLBFGSB
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import (
    CallbackRecorder,
    CountingObjective,
    QuadraticNoDerivatives,
    QuadraticWithJacobian,
    Rosenbrock,
    assert_stops_at,
)

BOX = [[-2.0, 2.0], [-2.0, 2.0]]


class TestScipyLBFGSB:
    def test_matches_todays_optimizer_on_rosenbrock(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[-1.2], [1.0]])
        # Today's optimizer infers its array type only from bind().
        today: LBFGSBOptimizer[Array] = LBFGSBOptimizer(gtol=1e-10)
        old = today.bind(Rosenbrock(bkd, 2), bounds).minimize(x0)
        new = ScipyLBFGSB(BackendCoordinates(bkd), gtol=1e-10).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bounds), Iterate(x0)
        )
        assert new.success()
        bkd.assert_allclose(new.optima(), old.optima(), rtol=1e-12)
        bkd.assert_allclose(new.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-5)
        assert new.nit() > 0

    def test_active_bound(self, bkd: Backend[Array]) -> None:
        # min |x - (3, -0.5)|^2 on [-2, 2]^2: the first bound is active.
        result = ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
            Formulation(
                BackendObjective(QuadraticWithJacobian(bkd, [3.0, -0.5])),
                bkd.asarray(BOX),
            ),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[2.0], [-0.5]]), atol=1e-6)

    def test_unbounded_without_gradient(self, bkd: Backend[Array]) -> None:
        result = ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
            Formulation(BackendObjective(QuadraticNoDerivatives(bkd, [1.0, -0.5]))),
            Iterate(bkd.asarray([[0.0], [0.0]])),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray([[1.0], [-0.5]]), atol=1e-5)

    def test_one_point_per_fun_call(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        counting = CountingObjective(BackendObjective(Rosenbrock(bkd, 2)))
        result = ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
            Formulation(counting, bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
        )
        raw_nfev = result.nit()  # at least one evaluation per iteration
        assert len(counting.opened) >= raw_nfev
        assert set(counting.opened) == {Needs(gradient=True)}

    def test_callback_gets_library_iterates(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bkd.asarray(BOX)),
            Iterate(bkd.asarray([[-1.2], [1.0]])),
            callback=recorder,
        )
        infos = recorder.infos
        assert [info.nit for info in infos] == list(range(1, len(infos) + 1))
        assert len(infos) == result.nit()
        iterates = recorder.iterates()
        bkd.assert_allclose(iterates[-1], result.optima(), rtol=1e-12)
        for info, x in zip(infos, iterates):
            assert info.value is not None
            bkd.assert_allclose(
                bkd.asarray([info.value]),
                Rosenbrock(bkd, 2)(x)[0],
                rtol=1e-12,
            )

    def test_result_iterate_restarts(self, bkd: Backend[Array]) -> None:
        optimizer = ScipyLBFGSB(BackendCoordinates(bkd))
        formulation = Formulation(
            BackendObjective(QuadraticWithJacobian(bkd, [1.0, -0.5])),
            bkd.asarray(BOX),
        )
        first = optimizer.minimize(formulation, Iterate(bkd.asarray([[0.0], [0.0]])))
        second = optimizer.minimize(formulation, first.iterate())
        bkd.assert_allclose(second.optima(), first.optima(), atol=1e-8)
        assert first.multipliers() is None

    def test_refuses_constraints(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        constraint = PyApproxLinearConstraint(
            bkd.asarray([[1.0, 1.0]]), bkd.asarray([0.0]), bkd.asarray([1.0]), bkd
        )
        with pytest.raises(ValueError, match="box bounds only"):
            ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
                Formulation(  # type: ignore[arg-type]
                    BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                    constraints=(constraint,),
                ),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )

    def test_refuses_inverted_bounds(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="exceeds"):
            ScipyLBFGSB(BackendCoordinates(bkd)).minimize(
                Formulation(
                    BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0])),
                    bkd.asarray([[1.0, -1.0], [-1.0, 1.0]]),
                ),
                Iterate(bkd.asarray([[0.0], [0.0]])),
            )

    def test_refuses_bad_start(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        formulation = Formulation(
            BackendObjective(QuadraticWithJacobian(bkd, [0.0, 0.0]))
        )
        optimizer = ScipyLBFGSB(BackendCoordinates(bkd))
        with pytest.raises(ValueError, match="one column"):
            optimizer.minimize(formulation, Iterate(bkd.ones((2, 2))))
        with pytest.raises(ValueError, match="multiplier blocks"):
            optimizer.minimize(
                formulation, Iterate(bkd.ones((2, 1)), (bkd.ones((1, 1)),))
            )

    def test_refuses_non_coordinates(self) -> None:
        with pytest.raises(TypeError, match="NumpyCoordinatesProtocol"):
            ScipyLBFGSB(object())  # type: ignore[arg-type]


class TestScipyLBFGSBStop:
    def test_stops_where_the_stop_test_asks(self, bkd: Backend[Array]) -> None:
        lbfgsb: ScipyLBFGSB[Array, Array] = ScipyLBFGSB(BackendCoordinates(bkd))
        start = Iterate(bkd.asarray([[-1.2], [1.0]]))
        infos = assert_stops_at(
            partial(
                lbfgsb.minimize,
                Formulation(BackendObjective(Rosenbrock(bkd, 2))),
                start,
            ),
            3,
        )
        assert infos[-1].x is not None
