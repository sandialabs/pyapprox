"""Tests for fitting a POD basis to snapshots.

The decomposition itself is the eigensolvers' and is tested with them.
What is pinned here is what the fit adds around it: centering, the
truncation rules, the sample-covariance scaling, and the metric
reaching the solver.
"""

import numpy as np
import pytest
from scipy.sparse import diags

from pyapprox.linalg.inner_product import (
    DiagonalInnerProduct,
    MassInnerProduct,
    m_orthonormality_drift,
)
from pyapprox.linalg.lowrank.pod import SnapshotBasis, fit_snapshot_basis
from pyapprox.linalg.lowrank.snapshot_eigensolvers import (
    MethodOfSnapshotsSolver,
    RandomizedSnapshotSolver,
    SVDSnapshotSolver,
)
from pyapprox.util.backends.protocols import Array, Backend


def _random(
    bkd: Backend[Array], ncoords: int = 10, nsamples: int = 8, seed: int = 0
) -> Array:
    rng = np.random.RandomState(seed)
    return bkd.asarray(rng.standard_normal((ncoords, nsamples)))


def _uniform(bkd: Backend[Array], ncoords: int = 10, nsamples: int = 6) -> Array:
    return bkd.asarray(np.random.rand(ncoords, nsamples))


class TestRecordedValues:
    """Pinned outputs for fixed inputs, so the fit cannot drift silently.

    Recorded from the snapshot KLE this fit was extracted from, on
    ``RandomState(0).standard_normal((5, 4))``.
    """

    _EUCLIDEAN_NTERMS3: dict[str, list[float] | list[list[float]]] = {
        "eigenvalues": [4.442897226804178, 2.382610532626541, 0.14736353954486586],
        "singular_values": [3.650848076873719, 2.673542892470518, 0.6648989537024386],
        "basis": [
            [0.7846294315743465, -0.3800087217933768, -0.17259148846179168],
            [0.479740933366417, 0.5416653884408857, 0.6786645328526821],
            [0.19347078121457928, -0.5031676865790735, 0.11229580305181479],
            [0.2530574435314391, 0.03246825483543783, -0.23373352506449677],
            [0.22964380908178206, 0.5549415013645603, -0.6651202311133426],
        ],
        "mean": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    _CENTERED_DIAGONAL: dict[str, list[float] | list[list[float]]] = {
        "eigenvalues": [3.5536422062162725, 0.7325393755749108, 0.08219884922126482],
        "singular_values": [3.265107443660747, 1.4824365506573063, 0.4965848846509471],
        "basis": [
            [0.03589508067964469, 0.929585059427572, -0.6119336414870966],
            [0.6066913816997579, 0.5327163588869707, 0.6604461887864723],
            [-0.30166206567225545, 0.43714050904207385, -0.2617419049098566],
            [0.1264370700308936, 0.13867626597855123, -0.046658319423812565],
            [0.5184413419604594, -0.15733260982413277, -0.41347879811122223],
        ],
        "mean": [
            1.3459601844105211,
            0.422252829875362,
            0.47642418206716686,
            0.41506257543987857,
            0.18697319293524545,
        ],
    }

    def _check(
        self,
        bkd: Backend[Array],
        fitted: SnapshotBasis[Array],
        expected: dict[str, list[float] | list[list[float]]],
    ) -> None:
        bkd.assert_allclose(
            fitted.eigenvalues, bkd.asarray(expected["eigenvalues"]), rtol=1e-12
        )
        bkd.assert_allclose(
            fitted.singular_values,
            bkd.asarray(expected["singular_values"]),
            rtol=1e-12,
        )
        bkd.assert_allclose(
            fitted.basis, bkd.asarray(expected["basis"]), rtol=1e-12, atol=1e-12
        )
        bkd.assert_allclose(
            fitted.mean, bkd.asarray(expected["mean"]), rtol=1e-12, atol=1e-12
        )

    def test_uncentered_euclidean(self, bkd: Backend[Array]) -> None:
        data = _random(bkd, 5, 4)
        fitted = fit_snapshot_basis(data, bkd, nterms=3, center=False)
        self._check(bkd, fitted, self._EUCLIDEAN_NTERMS3)

    def test_centered_diagonal_metric(self, bkd: Backend[Array]) -> None:
        data = _random(bkd, 5, 4)
        weights = bkd.asarray(np.linspace(0.5, 2.0, 5))
        fitted = fit_snapshot_basis(
            data, bkd, metric=DiagonalInnerProduct(weights, bkd)
        )
        self._check(bkd, fitted, self._CENTERED_DIAGONAL)


class TestTermValidation:
    """nterms must not exceed what the sample matrix can supply.

    A count above ``min(nstates, nsamples)`` is refused from the shape
    alone, before any work. A count within that bound but above the
    *numerical* rank is invisible to counting and is caught from the
    spectrum instead.
    """

    def test_rejects_more_terms_than_samples(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="exceeds the rank"):
            fit_snapshot_basis(_uniform(bkd), bkd, nterms=7, center=False)

    def test_rejects_more_terms_than_coords(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="exceeds the rank"):
            fit_snapshot_basis(
                _uniform(bkd, ncoords=4, nsamples=20), bkd, nterms=5, center=False
            )

    def test_rejects_nonpositive_terms(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            fit_snapshot_basis(_uniform(bkd), bkd, nterms=0)

    def test_default_is_the_rank_not_ncoords(self, bkd: Backend[Array]) -> None:
        fitted = fit_snapshot_basis(
            _uniform(bkd, ncoords=10, nsamples=6), bkd, center=False
        )
        assert fitted.nterms() == 6
        assert fitted.nstates() == 10

    def test_rejects_centered_data_at_full_sample_count(
        self, bkd: Backend[Array]
    ) -> None:
        """Centering costs one term, which only the spectrum reveals.

        Matched on the eigenvalue message to pin *which* guard fires: a
        shape-based refusal here would mean the spectrum was never
        consulted.
        """
        with pytest.raises(ValueError, match="eigenvalues at or below"):
            fit_snapshot_basis(_uniform(bkd), bkd, nterms=6, center=True)

    def test_accepts_centered_data_one_term_lower(self, bkd: Backend[Array]) -> None:
        fitted = fit_snapshot_basis(_uniform(bkd), bkd, nterms=5, center=True)
        assert fitted.nterms() == 5

    def test_rejects_constant_data(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="no usable modes"):
            fit_snapshot_basis(bkd.zeros((10, 6)), bkd, nterms=1, center=False)


class TestTruncation:
    def test_an_explicit_count_reaches_the_solver(self, bkd: Backend[Array]) -> None:
        """Not merely applied afterwards, which two solvers cannot tell apart.

        An approximate solver never forms the whole spectrum and refuses
        to be asked for its rank, so it succeeds only if the count was
        passed rather than the result sliced.
        """
        fitted = fit_snapshot_basis(
            _random(bkd),
            bkd,
            nterms=3,
            eigensolver=RandomizedSnapshotSolver(bkd, seed=0),
        )
        assert fitted.nterms() == 3
        assert fitted.basis.shape == (10, 3)

    def test_a_variance_fraction_still_asks_for_everything(
        self, bkd: Backend[Array]
    ) -> None:
        fitted = fit_snapshot_basis(_random(bkd), bkd, variance_fraction=0.9)
        assert 0 < fitted.nterms() <= 8

    def test_variance_fraction_keeps_fewer_modes_than_the_rank(
        self, bkd: Backend[Array]
    ) -> None:
        data = _random(bkd)
        full = fit_snapshot_basis(data, bkd, center=False).nterms()
        partial = fit_snapshot_basis(
            data, bkd, variance_fraction=0.5, center=False
        ).nterms()
        assert 1 <= partial < full

    def test_variance_fraction_is_monotone(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        counts = [
            fit_snapshot_basis(data, bkd, variance_fraction=f).nterms()
            for f in (0.3, 0.6, 0.9)
        ]
        assert counts[0] <= counts[1] <= counts[2]

    def test_rejects_nterms_with_variance_fraction(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="not both"):
            fit_snapshot_basis(_random(bkd), bkd, nterms=3, variance_fraction=0.9)


class TestCentering:
    def test_center_subtracts_the_sample_mean(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        fitted = fit_snapshot_basis(data, bkd, center=True)
        bkd.assert_allclose(fitted.mean, bkd.mean(data, axis=1), rtol=1e-12)

    def test_uncentered_reports_a_zero_mean(self, bkd: Backend[Array]) -> None:
        fitted = fit_snapshot_basis(_random(bkd), bkd, center=False)
        bkd.assert_allclose(fitted.mean, bkd.zeros((10,)), atol=0.0)

    def test_center_matches_centering_by_hand(self, bkd: Backend[Array]) -> None:
        """The argument is a convenience, not a different computation."""
        data = _random(bkd)
        mean = bkd.mean(data, axis=1)
        by_hand = fit_snapshot_basis(data - mean[:, None], bkd, nterms=4, center=False)
        by_arg = fit_snapshot_basis(data, bkd, nterms=4, center=True)
        bkd.assert_allclose(by_arg.basis, by_hand.basis, rtol=1e-12)
        bkd.assert_allclose(by_arg.eigenvalues, by_hand.eigenvalues, rtol=1e-12)

    def test_center_costs_one_mode(self, bkd: Backend[Array]) -> None:
        """Subtracting the mean makes the columns linearly dependent."""
        data = _random(bkd)
        assert (
            fit_snapshot_basis(data, bkd, center=True).nterms()
            == fit_snapshot_basis(data, bkd, center=False).nterms() - 1
        )

    def test_center_by_subtracts_the_field_given(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        field = bkd.asarray(np.linspace(0.5, 1.5, 10))
        fitted = fit_snapshot_basis(data, bkd, center=False, center_by=field)
        bkd.assert_allclose(fitted.mean, field, rtol=1e-12)

    def test_center_by_matches_centering_by_hand(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        field = bkd.asarray(np.linspace(0.5, 1.5, 10))
        by_hand = fit_snapshot_basis(data - field[:, None], bkd, nterms=4, center=False)
        by_arg = fit_snapshot_basis(data, bkd, nterms=4, center=False, center_by=field)
        bkd.assert_allclose(by_arg.basis, by_hand.basis, rtol=1e-12)
        bkd.assert_allclose(by_arg.eigenvalues, by_hand.eigenvalues, rtol=1e-12)

    def test_center_by_accepts_a_column(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        field = bkd.asarray(np.linspace(0.5, 1.5, 10))
        fitted = fit_snapshot_basis(
            data, bkd, center=False, center_by=bkd.reshape(field, (10, 1))
        )
        bkd.assert_allclose(fitted.mean, field, rtol=1e-12)

    def test_rejects_center_by_with_center(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="not both"):
            fit_snapshot_basis(
                _random(bkd), bkd, center=True, center_by=bkd.zeros((10,))
            )


class TestMetric:
    def test_basis_is_orthonormal_in_the_metric(self, bkd: Backend[Array]) -> None:
        weights = bkd.asarray(np.linspace(0.5, 2.0, 10))
        metric = DiagonalInnerProduct(weights, bkd)
        fitted = fit_snapshot_basis(_random(bkd), bkd, nterms=4, metric=metric)
        assert m_orthonormality_drift(fitted.basis, metric, bkd) < 1e-12

    def test_metric_changes_the_basis(self, bkd: Backend[Array]) -> None:
        data = _random(bkd)
        weights = bkd.asarray(np.linspace(0.5, 2.0, 10))
        weighted = fit_snapshot_basis(
            data, bkd, nterms=4, metric=DiagonalInnerProduct(weights, bkd)
        )
        euclidean = fit_snapshot_basis(data, bkd, nterms=4)
        assert not bkd.to_bool(
            bkd.all(bkd.abs(weighted.basis - euclidean.basis) < 1e-6)
        )

    def test_sparse_metric_works_through_the_gram_solver(
        self, bkd: Backend[Array]
    ) -> None:
        """The default solver for a metric with no cheap square root."""
        data = _uniform(bkd, ncoords=12, nsamples=8)
        weights = np.linspace(0.5, 2.0, 12)
        sparse = fit_snapshot_basis(
            data,
            bkd,
            nterms=4,
            center=False,
            metric=MassInnerProduct(diags(weights), bkd),
        )
        diagonal = fit_snapshot_basis(
            data,
            bkd,
            nterms=4,
            center=False,
            metric=DiagonalInnerProduct(bkd.asarray(weights), bkd),
        )
        bkd.assert_allclose(sparse.eigenvalues, diagonal.eigenvalues, rtol=1e-8)


class TestEigensolverInjection:
    def test_injected_solver_matches_the_default(self, bkd: Backend[Array]) -> None:
        data = _uniform(bkd, ncoords=12, nsamples=8)
        default = fit_snapshot_basis(data, bkd, nterms=4, center=False)
        injected = fit_snapshot_basis(
            data, bkd, nterms=4, center=False, eigensolver=SVDSnapshotSolver(bkd)
        )
        bkd.assert_allclose(injected.eigenvalues, default.eigenvalues, rtol=1e-12)

    def test_the_two_solvers_give_the_same_basis(self, bkd: Backend[Array]) -> None:
        data = _uniform(bkd, ncoords=12, nsamples=8)
        svd = fit_snapshot_basis(
            data, bkd, nterms=4, center=False, eigensolver=SVDSnapshotSolver(bkd)
        )
        gram = fit_snapshot_basis(
            data,
            bkd,
            nterms=4,
            center=False,
            eigensolver=MethodOfSnapshotsSolver(bkd),
        )
        bkd.assert_allclose(gram.eigenvalues, svd.eigenvalues, rtol=1e-8)
        bkd.assert_allclose(gram.basis, svd.basis, rtol=1e-6, atol=1e-8)


class TestSpectrumConventions:
    """Three scalings of one spectrum, and their relations are exact."""

    def test_eigenvalues_are_singular_values_scaled(self, bkd: Backend[Array]) -> None:
        nsamples = 6
        fitted = fit_snapshot_basis(
            _uniform(bkd, 10, nsamples), bkd, nterms=4, center=False
        )
        bkd.assert_allclose(
            fitted.eigenvalues,
            fitted.singular_values**2 / (nsamples - 1),
            rtol=1e-12,
        )
        bkd.assert_allclose(
            fitted.standard_deviations**2, fitted.eigenvalues, rtol=1e-12
        )

    def test_singular_values_are_descending_and_positive(
        self, bkd: Backend[Array]
    ) -> None:
        svals = fit_snapshot_basis(
            _uniform(bkd), bkd, nterms=4, center=False
        ).singular_values
        assert svals.shape == (4,)
        assert bkd.to_bool(bkd.all(svals > 0.0))
        assert bkd.to_bool(bkd.all(svals[:-1] >= svals[1:]))

    def test_singular_values_reconstruct_the_snapshot_energy(
        self, bkd: Backend[Array]
    ) -> None:
        """At full rank, sum s_i^2 is the squared Frobenius norm."""
        data = _random(bkd)
        fitted = fit_snapshot_basis(data, bkd, center=False)
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(fitted.singular_values**2), (1,)),
            bkd.reshape(bkd.sum(data**2), (1,)),
            rtol=1e-12,
        )
