"""Derivatives of Evtushenko's objective and nonlinear constraint, checked
by finite differences."""

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox_benchmarks.functions.algebraic.evutushenko import (
    EvtushenkoNonLinearConstraint,
    EvtushenkoObjective,
)

SAMPLE = [[0.1], [0.7], [0.2]]


class TestEvtushenkoObjective:
    def test_jacobian(self, bkd: Backend[Array]) -> None:
        checker = DerivativeChecker(EvtushenkoObjective(bkd))
        errors = checker.check_derivatives(bkd.asarray(SAMPLE))
        assert bkd.to_bool(checker.error_ratio(errors[0]) <= 1e-6)

    def test_hvp(self, bkd: Backend[Array]) -> None:
        checker = DerivativeChecker(EvtushenkoObjective(bkd))
        errors = checker.check_derivatives(bkd.asarray(SAMPLE))
        assert bkd.to_bool(checker.error_ratio(errors[1]) <= 1e-6)


class TestEvtushenkoNonLinearConstraint:
    def test_jacobian(self, bkd: Backend[Array]) -> None:
        # Forward differences reach a ratio of only about 5e-7 here, too
        # close to the tolerance to hold across platform BLAS; central
        # differences reach about 1.5e-8.
        checker = DerivativeChecker(EvtushenkoNonLinearConstraint(bkd))
        errors = checker.check_derivatives(bkd.asarray(SAMPLE), central=True)
        assert bkd.to_bool(checker.error_ratio(errors[0]) <= 1e-6)

    def test_whvp(self, bkd: Backend[Array]) -> None:
        checker = DerivativeChecker(EvtushenkoNonLinearConstraint(bkd))
        errors = checker.check_derivatives(
            bkd.asarray(SAMPLE), weights=bkd.ones((1, 1))
        )
        assert bkd.to_bool(checker.error_ratio(errors[1]) <= 1e-6)
