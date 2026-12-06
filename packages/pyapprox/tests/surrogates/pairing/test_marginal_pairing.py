"""An injected marginal pairing reaches every constructor that pairs.

``_ShiftedLegendre`` pairs any marginal with Legendre mapped onto
[0, 2], whatever the marginal says. Under it, a U(0, 1) marginal is
treated as U(0, 2), so every expectation of x comes out 1 instead of
the true 0.5: a result of 1 proves the injected pairing, not the
default one, chose the polynomial.
"""

import pickle
from typing import Callable, Union

import pytest

from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.probability.univariate.gamma import GammaMarginal
from pyapprox.probability.univariate.uniform import UniformMarginal
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.surrogates.affine.expansions.pce import create_pce_from_marginals
from pyapprox.surrogates.pairing.marginal_bases import (
    DefaultPairing,
    MarginalPolynomial,
    create_bases_1d,
    create_basis_1d,
    exact_polynomial_for_marginal,
    transform_for_marginal,
)
from pyapprox.surrogates.pairing.marginal_quadrature import (
    cubature_for_marginals,
    gauss_rule_for_marginal,
    marginal_subset_rules,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


class _ShiftedLegendre:
    """Legendre on [0, 2] for every marginal."""

    def pair(
        self, marginal: MarginalProtocol[Array], bkd: Backend[Array]
    ) -> MarginalPolynomial[Array]:
        return MarginalPolynomial(
            LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 2.0)
        )


def _x(samples: Array) -> Array:
    return samples[0:1]


class TestInjectedPairing:
    def test_gauss_rule(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(0.0, 1.0, bkd)
        points, _ = gauss_rule_for_marginal(marginal, 1, bkd, _ShiftedLegendre())
        bkd.assert_allclose(points, bkd.asarray([[1.0]]), rtol=1e-14)

    def test_cubature(self, bkd: Backend[Array]) -> None:
        marginals = [UniformMarginal(0.0, 1.0, bkd)]
        samples, weights = cubature_for_marginals(
            marginals, [2], bkd, _ShiftedLegendre()
        )
        bkd.assert_allclose(
            quadrature_sum(_x(samples), weights, bkd),
            bkd.asarray([[1.0]]),
            rtol=1e-14,
        )

    def test_subset_rules(self, bkd: Backend[Array]) -> None:
        marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(2)]
        rules = marginal_subset_rules(marginals, [2, 2], bkd, _ShiftedLegendre())
        bkd.assert_allclose(rules([1]).integrate(_x), bkd.asarray([[1.0]]), rtol=1e-14)

    def test_bases(self, bkd: Backend[Array]) -> None:
        marginals = [UniformMarginal(0.0, 1.0, bkd)]
        for basis in [
            create_basis_1d(marginals[0], bkd, _ShiftedLegendre()),
            create_bases_1d(marginals, bkd, _ShiftedLegendre())[0],
        ]:
            basis.set_nterms(1)
            points, _ = basis.gauss_quadrature_rule(1)
            bkd.assert_allclose(points, bkd.asarray([[1.0]]), rtol=1e-14)

    def test_transform(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(0.0, 1.0, bkd)
        transform = transform_for_marginal(marginal, bkd, _ShiftedLegendre())
        bkd.assert_allclose(
            transform.map_from_canonical(bkd.asarray([[-1.0, 1.0]])),
            bkd.asarray([[0.0, 2.0]]),
            rtol=1e-14,
        )

    def test_pce(self, bkd: Backend[Array]) -> None:
        # The degree-1 orthonormal Legendre term on [0, 2] is sqrt(3)(x - 1),
        # which vanishes at x = 1; on [0, 1] it would not.
        marginals = [UniformMarginal(0.0, 1.0, bkd)]
        pce = create_pce_from_marginals(marginals, 1, bkd, pairing=_ShiftedLegendre())
        values = pce.basis_matrix(bkd.asarray([[1.0]]))
        bkd.assert_allclose(values, bkd.asarray([[1.0, 0.0]]), atol=1e-14)


class TestDefaultPairing:
    def test_matches_omitted_pairing(self, bkd: Backend[Array]) -> None:
        marginals = [UniformMarginal(0.0, 1.0, bkd), UniformMarginal(-2.0, 3.0, bkd)]
        samples, weights = cubature_for_marginals(marginals, [3, 4], bkd)
        injected_samples, injected_weights = cubature_for_marginals(
            marginals, [3, 4], bkd, DefaultPairing()
        )
        bkd.assert_allclose(injected_samples, samples, rtol=0.0, atol=0.0)
        bkd.assert_allclose(injected_weights, weights, rtol=0.0, atol=0.0)

    def test_pickles(self) -> None:
        assert isinstance(pickle.loads(pickle.dumps(DefaultPairing())), DefaultPairing)


class TestRejectsNonPairing:
    def test_cubature(self, bkd: Backend[Array]) -> None:
        marginals = [UniformMarginal(0.0, 1.0, bkd)]
        with pytest.raises(TypeError, match="MarginalPairingProtocol"):
            cubature_for_marginals(marginals, [2], bkd, object())  # type: ignore[arg-type]

    def test_basis(self, bkd: Backend[Array]) -> None:
        marginal = UniformMarginal(0.0, 1.0, bkd)
        with pytest.raises(TypeError, match="MarginalPairingProtocol"):
            create_basis_1d(marginal, bkd, object())  # type: ignore[arg-type]


def _paired_rows(
    marginal: Union[BetaMarginal[Array], GammaMarginal[Array]],
    params: Array,
    bkd: Backend[Array],
) -> Array:
    """The first 8 recurrence rows of the marginal's paired polynomial,
    flattened, with its active hyperparameters set to ``params``."""
    marginal.hyp_list().set_active_values(params)
    pair = exact_polynomial_for_marginal(marginal, bkd)
    assert pair is not None
    pair.polynomial.set_nterms(8)
    return bkd.flatten(pair.polynomial.recursion_coefficients())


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


class TestShapeParameterGradients:
    """Gradients reach a marginal's shape parameters through the pairing.

    The pairing passes Beta's (alpha, beta) to Jacobi(beta - 1, alpha - 1)
    and Gamma's shape to Laguerre(shape - 1) as arrays, so the recurrence
    rows differentiate in the marginal's (log) hyperparameters; autodiff
    must match central differences. Gamma's scale only maps points, so its
    column is zero.
    """

    @pytest.mark.parametrize(
        "make",
        [
            lambda bkd: BetaMarginal(2.0, 5.0, bkd),
            lambda bkd: GammaMarginal(3.0, 2.0, bkd),
        ],
        ids=["beta", "gamma"],
    )
    def test_rows_match_finite_differences(
        self,
        autodiff_bkd: AutodiffBackend[Array],
        make: Callable[
            [Backend[Array]], Union[BetaMarginal[Array], GammaMarginal[Array]]
        ],
    ) -> None:
        bkd = autodiff_bkd
        marginal = make(bkd)
        params = marginal.hyp_list().get_active_values()

        def rows(values: Array) -> Array:
            return _paired_rows(marginal, values, bkd)

        jacobian = bkd.jacobian(rows, params)
        expected = _central_differences(rows, params, bkd)
        marginal.hyp_list().set_active_values(params)
        bkd.assert_allclose(jacobian, expected, rtol=1e-6, atol=1e-8)
        assert float(bkd.max(bkd.abs(jacobian))) > 0.1
