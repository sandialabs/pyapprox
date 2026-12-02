"""Tests for the FunctionTrain sweep primitives.

The parameter vjp and jvp are checked against the assembled parameter
Jacobian, against each other (dot-product identity), and against finite
differences, on a rank-3 PCE train (nqoi = 1, all expansions trainable)
and an additive train (nqoi = 2, constant expansions with no
parameters).
"""

from typing import List, Tuple

import numpy as np
import pytest

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.probability import UniformMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.surrogates.affine.protocols import BasisExpansionProtocol
from pyapprox.surrogates.functiontrain import (
    FunctionTrain,
    create_additive_functiontrain,
    create_pce_functiontrain,
)
from pyapprox.surrogates.functiontrain.compute import (
    cache_basis_matrices,
    core_values,
    ft_jacobian_wrt_params_cached,
    left_products,
    params_perturbations,
    params_vjp,
    right_products,
    sweep_jvp,
    value_from_left_products,
)
from pyapprox.util.backends.protocols import Array, Backend


def _pce_train(bkd: Backend[Array], nvars: int) -> FunctionTrain[Array]:
    marginals = [UniformMarginal(-1.0, 1.0, bkd) for _ in range(nvars)]
    ranks = [3] * (nvars - 1)
    return create_pce_functiontrain(marginals, 3, ranks, bkd, init_scale=0.5)


def _additive_train(bkd: Backend[Array], nqoi: int) -> FunctionTrain[Array]:
    expansions: List[BasisExpansionProtocol[Array]] = []
    for _ in range(3):
        bases_1d = create_bases_1d([UniformMarginal(-1.0, 1.0, bkd)], bkd)
        indices = compute_hyperbolic_indices(1, 2, 1.0, bkd)
        basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
        expansion = BasisExpansion(basis, bkd, nqoi=nqoi)
        expansion.set_coefficients(
            bkd.asarray(np.random.randn(expansion.nterms(), nqoi))
        )
        expansions.append(expansion)
    return create_additive_functiontrain(expansions, bkd, nqoi)


def _trains(bkd: Backend[Array]) -> List[Tuple[str, FunctionTrain[Array]]]:
    return [
        ("pce4", _pce_train(bkd, 4)),
        ("pce1", _pce_train(bkd, 1)),
        ("additive_nqoi2", _additive_train(bkd, 2)),
    ]


class TestSweepPrimitives:
    @pytest.fixture(autouse=True)
    def _seed(self) -> None:
        np.random.seed(7)

    def _setup(
        self, bkd: Backend[Array], ft: FunctionTrain[Array]
    ) -> Tuple[Array, List[Array], List[Array], List[Array], dict[int, Array]]:
        samples = bkd.asarray(np.random.uniform(-1, 1, (ft.nvars(), 11)))
        cache = cache_basis_matrices(ft.cores(), samples, bkd)
        values = core_values(ft.cores(), samples, cache, bkd)
        return (
            samples,
            values,
            left_products(values, bkd),
            right_products(values, bkd),
            cache,
        )

    def test_value_and_right_products(self, bkd: Backend[Array]) -> None:
        """The forward sweep gives the train's value; the backward sweep's
        first product is the same value."""
        for _, ft in _trains(bkd):
            samples, _, lefts, rights, _ = self._setup(bkd, ft)
            bkd.assert_allclose(value_from_left_products(lefts), ft(samples))
            bkd.assert_allclose(rights[0][0, 0].T, ft(samples), rtol=1e-12)

    def test_vjp_and_jvp_match_the_assembled_jacobian(
        self, bkd: Backend[Array]
    ) -> None:
        for name, ft in _trains(bkd):
            samples, _, lefts, rights, cache = self._setup(bkd, ft)
            jac = ft_jacobian_wrt_params_cached(ft.cores(), samples, cache, bkd)
            nsamples, nqoi = samples.shape[1], ft.nqoi()
            assert jac.shape == (nsamples, nqoi, ft.nparams()), name

            w = bkd.asarray(np.random.randn(nqoi, nsamples))
            vjp = params_vjp(ft.cores(), samples, cache, lefts, rights, w, bkd)
            bkd.assert_allclose(vjp, bkd.einsum("qn,nqp->p", w, jac), rtol=1e-12)

            v = bkd.asarray(np.random.randn(ft.nparams()))
            jvp = sweep_jvp(
                lefts,
                rights,
                params_perturbations(ft.cores(), samples, cache, v, bkd),
                bkd,
            )
            bkd.assert_allclose(jvp, bkd.einsum("nqp,p->qn", jac, v), rtol=1e-12)

    def test_dot_product_identity(self, bkd: Backend[Array]) -> None:
        """<J v, w> = <v, J^T w> to rounding."""
        for _, ft in _trains(bkd):
            samples, _, lefts, rights, cache = self._setup(bkd, ft)
            w = bkd.asarray(np.random.randn(ft.nqoi(), samples.shape[1]))
            v = bkd.asarray(np.random.randn(ft.nparams()))
            jvp = sweep_jvp(
                lefts,
                rights,
                params_perturbations(ft.cores(), samples, cache, v, bkd),
                bkd,
            )
            vjp = params_vjp(ft.cores(), samples, cache, lefts, rights, w, bkd)
            bkd.assert_allclose(
                bkd.reshape(bkd.sum(jvp * w), (1,)),
                bkd.reshape(bkd.sum(v * vjp), (1,)),
                rtol=1e-12,
            )

    def test_vjp_passes_derivative_checker(self, bkd: Backend[Array]) -> None:
        """theta -> <w, f_theta(X)> has gradient params_vjp(w)."""
        for _, ft in _trains(bkd):
            samples = bkd.asarray(np.random.uniform(-1, 1, (ft.nvars(), 9)))
            cache = cache_basis_matrices(ft.cores(), samples, bkd)
            w = bkd.asarray(np.random.randn(ft.nqoi(), samples.shape[1]))

            def weighted(params: Array, ft: FunctionTrain[Array] = ft) -> Array:
                values = ft.with_params(bkd.flatten(params))(samples)
                return bkd.reshape(bkd.sum(w * values), (1, 1))

            def gradient(params: Array, ft: FunctionTrain[Array] = ft) -> Array:
                cores = ft.with_params(bkd.flatten(params)).cores()
                values = core_values(cores, samples, cache, bkd)
                lefts = left_products(values, bkd)
                rights = right_products(values, bkd)
                return bkd.reshape(
                    params_vjp(cores, samples, cache, lefts, rights, w, bkd), (1, -1)
                )

            function = FunctionWithJacobianFromCallable(
                1, ft.nparams(), weighted, gradient, bkd
            )
            checker = DerivativeChecker(function)
            params = bkd.reshape(ft._flatten_params(), (-1, 1))
            errors = checker.check_derivatives(params, relative=True, verbosity=0)
            assert float(checker.error_ratio(errors[0])) <= 1e-6

    def test_input_bundle_jvp_is_the_jacobian_applied(
        self, bkd: Backend[Array]
    ) -> None:
        """The train declares jacobian, jacobian_batch and jvp; the jvp
        equals J v and the batch rows equal the single-sample Jacobians."""
        for name, ft in _trains(bkd):
            derivatives = ft.derivatives()
            jacobian, batch, jvp = (
                derivatives.jacobian,
                derivatives.jacobian_batch,
                derivatives.jvp,
            )
            assert jacobian is not None and batch is not None and jvp is not None
            samples = bkd.asarray(np.random.uniform(-1, 1, (ft.nvars(), 4)))
            jacobians = batch(samples)
            assert jacobians.shape == (4, ft.nqoi(), ft.nvars()), name
            for ii in range(4):
                sample = samples[:, ii : ii + 1]
                bkd.assert_allclose(jacobian(sample), jacobians[ii], rtol=1e-12)
                vec = bkd.asarray(np.random.randn(ft.nvars(), 1))
                bkd.assert_allclose(
                    jvp(sample, vec), jacobians[ii] @ vec, rtol=1e-12, atol=1e-14
                )

    def test_no_trainable_core_has_no_perturbation(self, bkd: Backend[Array]) -> None:
        """A zero direction gives a zero change; the additive train's
        constant-only rows contribute nothing."""
        ft = _additive_train(bkd, 2)
        samples, _, lefts, rights, cache = self._setup(bkd, ft)
        zero = bkd.zeros((ft.nparams(),))
        jvp = sweep_jvp(
            lefts,
            rights,
            params_perturbations(ft.cores(), samples, cache, zero, bkd),
            bkd,
        )
        bkd.assert_allclose(jvp, bkd.zeros((ft.nqoi(), samples.shape[1])))
