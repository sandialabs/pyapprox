"""BackendRolSolver with constraints: equalities given to ROL as
c(x) - ub = 0, multipliers in the formulation's order with SciPy's sign,
linear constraints projected or lumped, starting multipliers, and the
refusals; BackendRolConstraint's points.

Most cases minimize |x - (2, 2)|^2 subject to x0 + x1 = 1 (or <= 1): the
optimum is (0.5, 0.5), where grad f = (-3, -3), so the KKT multiplier of
the sum constraint is 3 (grad f + J^T v = 0).
"""

from typing import List

import pytest

pytest.importorskip("pyrol")

import pyrol  # noqa: E402
from pyrol.pyrol.ROL import UpdateType  # noqa: E402

from pyapprox.optimization.backend_objective import BackendObjective  # noqa: E402
from pyapprox.optimization.formulation import Formulation  # noqa: E402
from pyapprox.optimization.iterate import Iterate  # noqa: E402
from pyapprox.optimization.minimize.constraints.linear import (  # noqa: E402
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.rol.rol_constraint import (  # noqa: E402
    BackendRolConstraint,
)
from pyapprox.optimization.minimize.rol.rol_linear import (  # noqa: E402
    ConstraintCounts,
    LumpedLinearConstraints,
    ProjectedLinearConstraints,
)
from pyapprox.optimization.minimize.rol.rol_solver import (  # noqa: E402
    BackendRolSolver,
    RolConstraint,
)
from pyapprox.optimization.minimize.rol.rol_vector import (  # noqa: E402
    RolStdVector,
    RolVectors,
)
from pyapprox.util.backends.precision import Precision  # noqa: E402
from pyapprox.util.backends.protocols import Array, Backend  # noqa: E402
from tests._helpers.optimizer_fixtures import (  # noqa: E402
    CallbackRecorder,
    QuadraticWithJacobianAndHVP,
    SumConstraint,
    SumConstraintWithJacobian,
    SumConstraintWithJacobianAndWHVP,
)

INF = float("inf")
BOX = [[-5.0, 5.0], [-5.0, 5.0]]
OPTIMUM = [[0.5], [0.5]]


def _params(step: str = "") -> pyrol.ParameterList:
    params = BackendRolSolver.default_parameters()
    if step:
        params["Step"]["Type"] = step
    return params


def _formulation(
    bkd: Backend[Array],
    *constraints: RolConstraint[Array],
    bounded: bool = False,
) -> Formulation[Array, Array, RolConstraint[Array]]:
    return Formulation(
        BackendObjective(QuadraticWithJacobianAndHVP(bkd, [2.0, 2.0])),
        bkd.asarray(BOX) if bounded else None,
        constraints,
    )


def _sum_linear(
    bkd: Backend[Array], lb: float, ub: float
) -> PyApproxLinearConstraint[Array]:
    return PyApproxLinearConstraint(
        bkd.asarray([[1.0, 1.0]]), bkd.asarray([lb]), bkd.asarray([ub]), bkd
    )


def _start(bkd: Backend[Array]) -> Iterate[Array]:
    return Iterate(bkd.zeros((2, 1)))


def _lumped(bkd: Backend[Array]) -> LumpedLinearConstraints[Array]:
    """Lumped linear constraints over ``bkd``'s arrays (the treatment holds
    no array, so its type comes from here)."""
    return LumpedLinearConstraints()


class TestConstrainedSolve:
    def test_nonlinear_equality_shifted_by_its_bounds(
        self, bkd: Backend[Array]
    ) -> None:
        """lb = ub = 1 means x0 + x1 = 1, not x0 + x1 = 0: the equality is
        shifted by its bound before ROL sees it."""
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)),
            _start(bkd),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)
        multipliers = result.multipliers()
        assert multipliers is not None and multipliers[0].shape == (1, 1)
        bkd.assert_allclose(multipliers[0], bkd.asarray([[3.0]]), rtol=1e-5)

    def test_nonlinear_inequality(self, bkd: Backend[Array]) -> None:
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, -INF, 1.0)),
            _start(bkd),
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)
        multipliers = result.multipliers()
        assert multipliers is not None
        bkd.assert_allclose(multipliers[0], bkd.asarray([[3.0]]), rtol=1e-5)

    def test_reports_the_objective_value(self, bkd: Backend[Array]) -> None:
        """ROL's value at the end is the objective's, not the augmented
        Lagrangian's: |(0.5, 0.5) - (2, 2)|^2 = 4.5."""
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)),
            _start(bkd),
        )
        bkd.assert_allclose(bkd.asarray([result.fun()]), bkd.asarray([4.5]), rtol=1e-6)

    def test_multipliers_in_formulation_order(self, bkd: Backend[Array]) -> None:
        """A nonlinear constraint before a linear one, lumped: each block
        belongs to its constraint and stationarity holds."""
        # min |x - (2, 2)|^2 s.t. x0 + x1 <= 1 (active), -10 <= x0 - x1 <= 10.
        linear = PyApproxLinearConstraint(
            bkd.asarray([[1.0, -1.0]]), bkd.asarray([-10.0]), bkd.asarray([10.0]), bkd
        )
        result = BackendRolSolver(bkd, linear=_lumped(bkd)).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, -INF, 1.0), linear),
            _start(bkd),
        )
        x = result.optima()
        bkd.assert_allclose(x, bkd.asarray(OPTIMUM), atol=1e-6)
        multipliers = result.multipliers()
        assert multipliers is not None and len(multipliers) == 2
        stationarity = (
            2.0 * (x - 2.0)
            + bkd.ones((2, 1)) * multipliers[0][0, 0]
            + bkd.asarray([[1.0], [-1.0]]) * multipliers[1][0, 0]
        )
        bkd.assert_allclose(stationarity, bkd.zeros((2, 1)), atol=1e-5)
        bkd.assert_allclose(multipliers[1], bkd.zeros((1, 1)), atol=1e-6)

    def test_constraint_without_jacobian(self, bkd: Backend[Array]) -> None:
        """ROL's finite-difference Jacobian products reach the optimum."""
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraint(bkd, 2, 1.0, 1.0)), _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-5)

    def test_unverified_step_reports_no_multipliers(self, bkd: Backend[Array]) -> None:
        """Moreau-Yosida reaches the optimum, but its multipliers are not
        among those checked against the KKT values in every case."""
        result = BackendRolSolver(bkd, parameters=_params("Moreau-Yosida")).minimize(
            _formulation(
                bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0), bounded=True
            ),
            _start(bkd),
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-5)
        assert result.multipliers() is None

    def test_callback_gets_outer_iterations(self, bkd: Backend[Array]) -> None:
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)),
            _start(bkd),
            callback=recorder,
        )
        assert [info.nit for info in recorder.infos] == list(range(1, result.nit() + 1))
        bkd.assert_allclose(recorder.iterates()[-1], result.optima(), rtol=1e-12)

    def test_refuses_a_non_constraint(self, numpy_bkd: Backend[Array]) -> None:
        """An object that is neither a linear nor a nonlinear constraint is
        refused before anything reads its bounds."""
        bkd = numpy_bkd
        with pytest.raises(TypeError, match="linear or nonlinear constraints"):
            BackendRolSolver(bkd).minimize(
                _formulation(bkd, object()),  # type: ignore[arg-type]
                _start(bkd),
            )


class TestLinearTreatments:
    def test_projected_keeps_every_iterate_feasible(self, bkd: Backend[Array]) -> None:
        """The default: with bounds, ROL's polyhedral projection holds
        x0 + x1 = 1 at every iterate; ROL computes no multiplier for it."""
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, _sum_linear(bkd, 1.0, 1.0), bounded=True),
            Iterate(bkd.asarray([[1.0], [0.0]])),
            callback=recorder,
        )
        assert result.success()
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)
        for x in recorder.iterates():
            bkd.assert_allclose(bkd.sum(x, axis=0), bkd.asarray([1.0]), rtol=1e-12)
        assert result.multipliers() is None

    def test_reduced_space_reports_no_iterates(self, bkd: Backend[Array]) -> None:
        """Without bounds or linear inequalities ROL optimizes over
        x - x_f, with x_f a feasible point, and maps back only at the end:
        reports carry no iterate, and the value and count are ROL's."""
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, _sum_linear(bkd, 1.0, 1.0)),
            Iterate(bkd.asarray([[1.0], [0.0]])),
            callback=recorder,
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)
        infos = recorder.infos
        assert infos and all(info.x is None for info in infos)
        assert [info.nit for info in infos] == list(range(1, result.nit() + 1))
        last = infos[-1].value
        assert last is not None
        bkd.assert_allclose(bkd.asarray([last]), bkd.asarray([result.fun()]))

    def test_inequality_reports_the_design_iterate(self, bkd: Backend[Array]) -> None:
        """With an inequality ROL's iterate holds x and the slacks; the
        reports carry x."""
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, -INF, 1.0)),
            _start(bkd),
            callback=recorder,
        )
        iterates = recorder.iterates()
        assert iterates[-1].shape == (2, 1)
        bkd.assert_allclose(iterates[-1], result.optima(), rtol=1e-12)

    def test_lumped_reports_the_multiplier(self, bkd: Backend[Array]) -> None:
        result = BackendRolSolver(bkd, linear=_lumped(bkd)).minimize(
            _formulation(bkd, _sum_linear(bkd, 1.0, 1.0)), _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)
        multipliers = result.multipliers()
        assert multipliers is not None
        bkd.assert_allclose(multipliers[0], bkd.asarray([[3.0]]), rtol=1e-5)

    def test_projected_linear_inequality(self, bkd: Backend[Array]) -> None:
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, _sum_linear(bkd, -INF, 1.0)), _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-6)

    def test_projected_refuses_what_rol_crashes_on(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="crashes"):
            BackendRolSolver(bkd).minimize(
                _formulation(
                    bkd,
                    _sum_linear(bkd, -INF, 1.0),
                    SumConstraintWithJacobian(bkd, 2, 1.0, 1.0),
                ),
                _start(bkd),
            )

    def test_projected_warns_on_starting_multipliers(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        start = Iterate(bkd.asarray([[1.0], [0.0]]), (bkd.ones((1, 1)),))
        with pytest.warns(UserWarning, match="projected"):
            BackendRolSolver(bkd).minimize(
                _formulation(bkd, _sum_linear(bkd, 1.0, 1.0)), start
            )

    @pytest.mark.parametrize(
        "counts, projected, lumped",
        [
            (ConstraintCounts(False, 1, 0, 0, 0), "unconstrained", "equality"),
            (ConstraintCounts(True, 1, 0, 0, 0), "bounds", "general"),
            (ConstraintCounts(False, 0, 1, 0, 0), "bounds", "general"),
            (ConstraintCounts(False, 1, 0, 1, 0), "equality", "equality"),
            (ConstraintCounts(False, 1, 0, 0, 1), "general", "general"),
            (ConstraintCounts(False, 0, 1, 0, 1), "general", "general"),
            (ConstraintCounts(True, 0, 0, 1, 0), "general", "general"),
            (ConstraintCounts(False, 0, 0, 0, 0), "unconstrained", "unconstrained"),
        ],
    )
    def test_problem_kinds(
        self, counts: ConstraintCounts, projected: str, lumped: str
    ) -> None:
        """The kinds ROL reported for each combination in a probe run."""
        assert ProjectedLinearConstraints().shape(counts).kind == projected
        assert LumpedLinearConstraints().shape(counts).kind == lumped

    @pytest.mark.parametrize(
        "counts, in_design_space",
        [
            (ConstraintCounts(False, 1, 0, 0, 0), False),
            (ConstraintCounts(False, 1, 0, 1, 0), False),
            (ConstraintCounts(False, 1, 0, 0, 1), False),
            (ConstraintCounts(True, 1, 0, 0, 0), True),
            (ConstraintCounts(False, 1, 1, 0, 0), True),
            (ConstraintCounts(True, 1, 0, 1, 0), True),
            (ConstraintCounts(False, 0, 1, 0, 0), True),
            (ConstraintCounts(False, 0, 0, 0, 1), True),
        ],
    )
    def test_reduced_spaces(
        self, counts: ConstraintCounts, in_design_space: bool
    ) -> None:
        """Where ROL's state held x - x_f in a probe run: projected linear
        equalities with neither bounds nor linear inequalities. Lumped,
        ROL never reduces."""
        projected = ProjectedLinearConstraints().shape(counts)
        assert projected.iterates_in_design_space == in_design_space
        assert LumpedLinearConstraints().shape(counts).iterates_in_design_space


class TestStartingMultipliers:
    def test_seed_the_augmented_lagrangian(self, bkd: Backend[Array]) -> None:
        """From the optimum, the KKT multiplier ends the run sooner than a
        zero one (1 outer iteration against 4 in a probe run)."""
        formulation = _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0))
        x0 = bkd.asarray(OPTIMUM)
        cold = BackendRolSolver(bkd).minimize(formulation, Iterate(x0))
        warm = BackendRolSolver(bkd).minimize(
            formulation, Iterate(x0, (bkd.asarray([[3.0]]),))
        )
        assert warm.nit() < cold.nit()
        bkd.assert_allclose(warm.optima(), bkd.asarray(OPTIMUM), atol=1e-6)

    def test_result_iterate_restarts(self, bkd: Backend[Array]) -> None:
        formulation = _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0))
        first = BackendRolSolver(bkd).minimize(formulation, _start(bkd))
        second = BackendRolSolver(bkd).minimize(formulation, first.iterate())
        assert second.nit() <= 1
        bkd.assert_allclose(second.optima(), first.optima(), atol=1e-6)

    def test_refuses_a_misshaped_block(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="shape"):
            BackendRolSolver(bkd).minimize(
                _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)),
                Iterate(bkd.zeros((2, 1)), (bkd.ones((2, 1)),)),
            )

    def test_scaling_on_reports_and_takes_none(self, numpy_bkd: Backend[Array]) -> None:
        """With ROL's default problem scaling the multipliers are of the
        scaled problem (-0.316 where the KKT value is -2 in a probe run)."""
        bkd = numpy_bkd
        params = _params()
        params["Step"]["Augmented Lagrangian"]["Use Default Problem Scaling"] = True
        formulation = _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0))
        result = BackendRolSolver(bkd, parameters=params).minimize(
            formulation, _start(bkd)
        )
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-5)
        assert result.multipliers() is None
        with pytest.raises(ValueError, match="scaling"):
            BackendRolSolver(bkd, parameters=params).minimize(
                formulation, Iterate(bkd.zeros((2, 1)), (bkd.ones((1, 1)),))
            )

    def test_refuses_stabilized_lcl(self, numpy_bkd: Backend[Array]) -> None:
        """It evaluates constraints at iterates it never announces."""
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="not one ROL runs"):
            BackendRolSolver(bkd, parameters=_params("Stabilized LCL")).minimize(
                _formulation(bkd, SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)),
                _start(bkd),
            )


def _column(bkd: Backend[Array], entries: List[float]) -> RolStdVector:
    return RolVectors(bkd).vector(bkd.asarray([[e] for e in entries]))


def _read(bkd: Backend[Array], vector: RolStdVector) -> Array:
    return RolVectors(bkd).column(vector)


class TestBackendRolConstraint:
    def test_one_jacobian_per_point(self, bkd: Backend[Array]) -> None:
        constraint = SumConstraintWithJacobian(bkd, 2, 1.0, 1.0)
        rol_constraint = BackendRolConstraint(constraint, bkd.zeros((1, 1)))
        x = _column(bkd, [0.3, 0.4])
        rol_constraint.update(x, UpdateType.Initial, 0)
        jv, ajv = _column(bkd, [0.0]), _column(bkd, [0.0, 0.0])
        for _ in range(3):
            rol_constraint.applyJacobian(jv, _column(bkd, [1.0, 2.0]), x, 0.0)
            rol_constraint.applyAdjointJacobian(ajv, _column(bkd, [2.0]), x, 0.0)
        assert constraint.njacobian_calls == 1
        bkd.assert_allclose(_read(bkd, jv), bkd.asarray([[3.0]]))
        bkd.assert_allclose(_read(bkd, ajv), bkd.asarray([[2.0], [2.0]]))
        rol_constraint.update(_column(bkd, [0.1, 0.1]), UpdateType.Trial, 1)
        rol_constraint.applyJacobian(jv, _column(bkd, [1.0, 2.0]), x, 0.0)
        assert constraint.njacobian_calls == 2

    def test_value_is_shifted(self, bkd: Backend[Array]) -> None:
        rol_constraint = BackendRolConstraint(
            SumConstraintWithJacobian(bkd, 2, 1.0, 1.0), bkd.asarray([[1.0]])
        )
        x = _column(bkd, [0.3, 0.4])
        rol_constraint.update(x, UpdateType.Initial, 0)
        c = _column(bkd, [0.0])
        rol_constraint.value(c, x, 0.0)
        bkd.assert_allclose(_read(bkd, c), bkd.asarray([[-0.3]]))

    def test_weighted_hessian_product(self, bkd: Backend[Array]) -> None:
        constraint = SumConstraintWithJacobianAndWHVP(bkd, 2, 1.0, 1.0)
        rol_constraint = BackendRolConstraint(constraint, bkd.zeros((1, 1)))
        x = _column(bkd, [0.3, 0.4])
        rol_constraint.update(x, UpdateType.Initial, 0)
        out = _column(bkd, [9.0, 9.0])
        rol_constraint.applyAdjointHessian(
            out, _column(bkd, [2.0]), _column(bkd, [1.0, 1.0]), x, 0.0
        )
        assert constraint.nwhvp_calls == 1
        bkd.assert_allclose(_read(bkd, out), bkd.zeros((2, 1)))

    def test_refuses_a_foreign_vector(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        rol_constraint = BackendRolConstraint(
            SumConstraintWithJacobian(bkd, 2, 1.0, 1.0), bkd.zeros((1, 1))
        )
        with pytest.raises(TypeError, match="StdVector"):
            rol_constraint.update(object(), UpdateType.Initial, 0)  # type: ignore[arg-type]

    def test_refuses_a_misshaped_shift(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        with pytest.raises(ValueError, match="shift"):
            BackendRolConstraint(
                SumConstraintWithJacobian(bkd, 2, 1.0, 1.0), bkd.zeros((1,))
            )


def _multiplier_rtol(bkd: Backend[Array]) -> float:
    # The augmented Lagrangian updates its multiplier from constraint values
    # computed in the backend's precision (1.2% off in single precision in
    # a probe run).
    return 5e-2 if bkd.precision() is Precision.SINGLE else 1e-5


class TestConstrainedSolveOnRolsVectors:
    @pytest.mark.parametrize("lb", [1.0, -INF], ids=["equality", "inequality"])
    def test_columns_in_the_configured_dtype(
        self, config_bkd: Backend[Array], lb: float
    ) -> None:
        """x0 + x1 = 1 and x0 + x1 <= 1 (whose iterate ROL partitions into
        x and a slack): the optimum, the multiplier and the reported design
        iterates are columns of the backend's dtype. The optimum is checked
        to 1e-4, as single-precision evaluations bound what ROL's double
        iterate reaches."""
        bkd = config_bkd
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        result = BackendRolSolver(bkd).minimize(
            _formulation(bkd, SumConstraintWithJacobian(bkd, 2, lb, 1.0)),
            _start(bkd),
            callback=recorder,
        )
        dtype = bkd.real_dtype()
        assert result.optima().dtype == dtype
        bkd.assert_allclose(result.optima(), bkd.asarray(OPTIMUM), atol=1e-4)
        multipliers = result.multipliers()
        assert multipliers is not None and multipliers[0].dtype == dtype
        bkd.assert_allclose(
            multipliers[0], bkd.asarray([[3.0]]), rtol=_multiplier_rtol(bkd)
        )
        iterates = recorder.iterates()
        assert iterates and all(
            x.shape == (2, 1) and x.dtype == dtype for x in iterates
        )

    def test_lumped_linear_multiplier_in_the_configured_dtype(
        self, config_bkd: Backend[Array]
    ) -> None:
        bkd = config_bkd
        result = BackendRolSolver(bkd, linear=_lumped(bkd)).minimize(
            _formulation(bkd, _sum_linear(bkd, 1.0, 1.0)), _start(bkd)
        )
        multipliers = result.multipliers()
        assert multipliers is not None
        assert multipliers[0].dtype == bkd.real_dtype()
        bkd.assert_allclose(
            multipliers[0], bkd.asarray([[3.0]]), rtol=_multiplier_rtol(bkd)
        )
