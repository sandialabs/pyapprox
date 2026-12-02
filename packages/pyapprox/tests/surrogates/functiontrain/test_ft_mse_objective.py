"""Tests for FunctionTrainMSEObjective, its points, and the stateless loss.

The point's value and gradient are checked against the loss and by
DerivativeChecker; one point evaluates the cores once for both; points
at interleaved parameters give fresh answers; undeclared requests and bad
shapes are refused. Autograd through the loss is checked in
test_ft_losses.py.
"""

from typing import List, Tuple
from unittest import mock

import numpy as np
import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.functions.needs import Needs
from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.optimization.points import PointObjectiveProtocol
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.surrogates.affine.protocols import BasisExpansionProtocol
from pyapprox.surrogates.functiontrain import (
    FunctionTrain,
    MSEFitter,
    create_additive_functiontrain,
    create_pce_functiontrain,
)
from pyapprox.surrogates.functiontrain import losses as losses_module
from pyapprox.surrogates.functiontrain.compute import core_values, right_products
from pyapprox.surrogates.functiontrain.losses import (
    FunctionTrainMSELoss,
    FunctionTrainMSEObjective,
)
from pyapprox.util.backends.protocols import Array, Backend

VALUE_AND_GRADIENT = Needs(value=True, gradient=True)


def _problem(
    bkd: Backend[Array], nvars: int = 3
) -> Tuple[FunctionTrain[Array], Array, Array]:
    marginals = [UniformMarginal(-1.0, 1.0, bkd) for _ in range(nvars)]
    ft = create_pce_functiontrain(marginals, 2, [2] * (nvars - 1), bkd, init_scale=0.5)
    samples = bkd.asarray(np.random.uniform(-1, 1, (nvars, 17)))
    values = bkd.asarray(np.random.randn(1, 17))
    return ft, samples, values


def _params(bkd: Backend[Array], ft: FunctionTrain[Array]) -> Array:
    return bkd.asarray(np.random.randn(ft.nparams(), 1))


class TestFunctionTrainMSEObjective:
    @pytest.fixture(autouse=True)
    def _seed(self) -> None:
        np.random.seed(3)

    def test_satisfies_point_objective_protocol(self, bkd: Backend[Array]) -> None:
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        assert isinstance(objective, PointObjectiveProtocol)
        assert objective.capabilities().gradient
        assert not objective.capabilities().hvp
        assert objective.space().descriptor().size == ft.nparams()

    def test_point_matches_the_loss(self, bkd: Backend[Array]) -> None:
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        loss = FunctionTrainMSELoss(ft, samples, values, bkd)
        x = _params(bkd, ft)
        point = objective.at(x, VALUE_AND_GRADIENT)
        bkd.assert_allclose(point.value(), loss(x), rtol=1e-12)
        bkd.assert_allclose(point.gradient(), loss.jacobian(x).T, rtol=1e-12)
        bkd.assert_allclose(point.x(), x)
        assert point.is_current()

    def test_loss_value_is_the_mse(self, bkd: Backend[Array]) -> None:
        """(1/2n) ||f(X) - Y||^2 against the train evaluated directly."""
        ft, samples, values = _problem(bkd)
        loss = FunctionTrainMSELoss(ft, samples, values, bkd)
        x = _params(bkd, ft)
        residual = ft.with_params(bkd.flatten(x))(samples) - values
        expected = 0.5 * bkd.sum(residual**2) / samples.shape[1]
        bkd.assert_allclose(loss(x), bkd.reshape(expected, (1, 1)), rtol=1e-12)

    def test_point_gradient_passes_derivative_checker(
        self, bkd: Backend[Array]
    ) -> None:
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)

        def value(x: Array) -> Array:
            return objective.at(x, Needs(value=True)).value()

        def jacobian(x: Array) -> Array:
            return objective.at(x, VALUE_AND_GRADIENT).gradient().T

        function = FunctionWithJacobianFromCallable(
            1, ft.nparams(), value, jacobian, bkd
        )
        checker = DerivativeChecker(function)
        errors = checker.check_derivatives(_params(bkd, ft), relative=True, verbosity=0)
        assert float(checker.error_ratio(errors[0])) <= 1e-6

    def test_loss_bundle_passes_derivative_checker(self, bkd: Backend[Array]) -> None:
        """The stateless loss's Derivatives bundle (jacobian) is correct."""
        ft, samples, values = _problem(bkd)
        loss = FunctionTrainMSELoss(ft, samples, values, bkd)
        assert loss.derivatives().jacobian is not None
        checker = DerivativeChecker(loss)
        errors = checker.check_derivatives(_params(bkd, ft), relative=True, verbosity=0)
        assert float(checker.error_ratio(errors[0])) <= 1e-6

    def test_one_core_evaluation_per_point(self, bkd: Backend[Array]) -> None:
        """Value and gradient at one point share one evaluation of the
        cores; a value-only point does not run the backward sweep."""
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        x = _params(bkd, ft)
        with (
            mock.patch.object(
                losses_module, "core_values", wraps=core_values
            ) as counted_values,
            mock.patch.object(
                losses_module, "right_products", wraps=right_products
            ) as counted_rights,
        ):
            point = objective.at(x, VALUE_AND_GRADIENT)
            point.value()
            point.gradient()
            point.value()
            point.gradient()
            assert counted_values.call_count == 1
            assert counted_rights.call_count == 1
            objective.at(x, Needs(value=True)).value()
            assert counted_values.call_count == 2
            assert counted_rights.call_count == 1

    def test_interleaved_points_are_fresh(self, bkd: Backend[Array]) -> None:
        """Points at x1, x2, x1 each answer for their own parameters."""
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        loss = FunctionTrainMSELoss(ft, samples, values, bkd)
        x1, x2 = _params(bkd, ft), _params(bkd, ft)
        answers: List[Tuple[Array, Array]] = []
        for x in (x1, x2, x1):
            point = objective.at(x, VALUE_AND_GRADIENT)
            answers.append((point.value(), point.gradient()))
        for (value, gradient), x in zip(answers, (x1, x2, x1)):
            bkd.assert_allclose(value, loss(x), rtol=1e-12)
            bkd.assert_allclose(gradient, loss.jacobian(x).T, rtol=1e-12)

    def test_point_copies_its_parameters(self, bkd: Backend[Array]) -> None:
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        x = _params(bkd, ft)
        point = objective.at(x, VALUE_AND_GRADIENT)
        expected = FunctionTrainMSELoss(ft, samples, values, bkd)(x)
        x = x + 1.0
        bkd.assert_allclose(point.value(), expected, rtol=1e-12)

    def test_refusals(self, bkd: Backend[Array]) -> None:
        ft, samples, values = _problem(bkd)
        objective = FunctionTrainMSEObjective(ft, samples, values, bkd)
        x = _params(bkd, ft)
        value_only = objective.at(x, Needs(value=True))
        with pytest.raises(ValueError, match="gradient was not declared"):
            value_only.gradient()
        gradient_only = objective.at(x, Needs(value=False, gradient=True))
        with pytest.raises(ValueError, match="value was not declared"):
            gradient_only.value()
        with pytest.raises(ValueError, match="exceed"):
            objective.at(x, Needs(value=True, hvp=True))
        with pytest.raises(ValueError, match="Hessian"):
            value_only.hvp(x)
        with pytest.raises(ValueError):
            objective.at(bkd.flatten(x), VALUE_AND_GRADIENT)
        with pytest.raises(ValueError, match="train_values"):
            FunctionTrainMSEObjective(ft, samples, values.T, bkd)


class TestMSEFitterRecovery:
    @pytest.fixture(autouse=True)
    def _seed(self) -> None:
        np.random.seed(5)

    def test_recovers_an_additive_train(self, bkd: Backend[Array]) -> None:
        """An additive train is linear in its coefficients, so the MSE fit
        is a convex least-squares problem: from a random start the default
        optimizer reproduces the generating train's values to 1e-6 and
        drives the loss to rounding."""
        expansions: List[BasisExpansionProtocol[Array]] = []
        for _ in range(3):
            bases_1d = create_bases_1d([UniformMarginal(-1.0, 1.0, bkd)], bkd)
            indices = compute_hyperbolic_indices(1, 3, 1.0, bkd)
            basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
            expansions.append(BasisExpansion(basis, bkd, nqoi=1))
        ft = create_additive_functiontrain(expansions, bkd, 1)
        truth = ft.with_params(bkd.asarray(np.random.randn(ft.nparams())))
        samples = bkd.asarray(np.random.uniform(-1, 1, (3, 40)))
        start = ft.with_params(bkd.asarray(np.random.randn(ft.nparams())))

        result = MSEFitter(bkd).fit(start, samples, truth(samples))

        assert result.converged()
        test_samples = bkd.asarray(np.random.uniform(-1, 1, (3, 25)))
        bkd.assert_allclose(
            result(test_samples), truth(test_samples), rtol=1e-6, atol=1e-6
        )
        assert result.final_loss() < 1e-12
