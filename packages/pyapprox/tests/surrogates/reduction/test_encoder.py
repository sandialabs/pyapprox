"""Tests for reading an expansion basis as a reduction.

The encoder holds an expansion rather than copying its arrays, so the
tests that matter are about the two views agreeing: that encode really
is the projection onto the basis the expansion was built from, and that
a capability the wrapped object cannot support is absent rather than
present-and-failing.

The expansions here are small local classes satisfying the encoder's own
protocol; the KLEs of ``randomfields`` are checked against it in
``tests/integration/surrogates__randomfields``.
"""

import os
import tracemalloc
from typing import Generic

import numpy as np
import pytest
from scipy.sparse import diags

from pyapprox.linalg.inner_product import (
    DiagonalInnerProduct,
    EuclideanInnerProduct,
    InnerProductProtocol,
    MassInnerProduct,
    m_orthonormality_drift,
)
from pyapprox.linalg.lowrank.basis_operator import BasisOperatorProtocol
from pyapprox.linalg.lowrank.basis_sinks import (
    ArrayBasisSink,
    MemmapBasisSink,
)
from pyapprox.linalg.lowrank.pod import fit_snapshot_basis
from pyapprox.linalg.lowrank.snapshot_eigensolvers import (
    MethodOfSnapshotsSolver,
)
from pyapprox.surrogates.kerneloperator.protocols import (
    FunctionEncoderProtocol,
    StdDecodingEncoderProtocol,
)
from pyapprox.surrogates.operatorlearning.protocols import (
    FieldEncoderProtocol,
)
from pyapprox.surrogates.reduction.encoder import (
    ExpansionBasisProtocol,
    FittedExpansionBasis,
    KLEEncoder,
    fit_kle_encoder,
)
from pyapprox.util.backends.protocols import Array, Backend


class _ArrayExpansion(Generic[Array]):
    """A basis and a mean given directly, the protocol's minimum."""

    def __init__(self, basis: Array, mean: Array, bkd: Backend[Array]) -> None:
        self._basis = basis
        self._mean = mean
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nterms(self) -> int:
        return int(self._basis.shape[1])

    def eigenvectors(self) -> Array:
        return self._basis

    def mean_field(self) -> Array:
        return self._mean


class _LognormalExpansion(_ArrayExpansion[Array]):
    """An expansion that reports exponentiating its field."""

    def use_log(self) -> bool:
        return True


class _OperatorExpansion(Generic[Array]):
    """An expansion that hands over its basis as operations."""

    def __init__(
        self,
        basis: BasisOperatorProtocol[Array],
        mean: Array,
        bkd: Backend[Array],
    ) -> None:
        self._basis = basis
        self._mean = mean
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nterms(self) -> int:
        return self._basis.nterms()

    def basis(self) -> BasisOperatorProtocol[Array]:
        return self._basis

    def eigenvectors(self) -> Array:
        return self._basis.to_array()

    def mean_field(self) -> Array:
        return self._mean


def _centered(
    bkd: Backend[Array], nstates: int = 12, nsamples: int = 8, seed: int = 0
) -> Array:
    rng = np.random.RandomState(seed)
    data = bkd.asarray(rng.standard_normal((nstates, nsamples)))
    return data - bkd.reshape(bkd.mean(data, axis=1), (nstates, 1))


def _fitted(
    bkd: Backend[Array],
    nterms: int = 4,
    metric: InnerProductProtocol[Array] | None = None,
) -> FittedExpansionBasis[Array]:
    """An uncentered POD basis of already-centered data."""
    return FittedExpansionBasis(
        fit_snapshot_basis(
            _centered(bkd), bkd, nterms=nterms, center=False, metric=metric
        ),
        bkd,
    )


def _orthonormal(
    bkd: Backend[Array], nstates: int, nterms: int, seed: int = 0
) -> Array:
    raw = np.random.RandomState(seed).standard_normal((nstates, nterms))
    return bkd.asarray(np.linalg.qr(raw)[0])


class TestProtocolConformance:
    def test_satisfies_the_encoder_protocols(self, bkd: Backend[Array]) -> None:
        enc = KLEEncoder(_fitted(bkd))
        assert isinstance(enc, FunctionEncoderProtocol)
        assert isinstance(enc, StdDecodingEncoderProtocol)

    def test_satisfies_the_field_encoder_protocol(self, bkd: Backend[Array]) -> None:
        """The one that lets it into an operator surrogate."""
        assert isinstance(KLEEncoder(_fitted(bkd)), FieldEncoderProtocol)

    def test_the_fitted_basis_satisfies_the_owned_protocol(
        self, bkd: Backend[Array]
    ) -> None:
        assert isinstance(_fitted(bkd), ExpansionBasisProtocol)

    def test_dimensions_come_from_the_basis(self, bkd: Backend[Array]) -> None:
        enc = KLEEncoder(_fitted(bkd, nterms=3))
        assert enc.full_dim() == 12
        assert enc.latent_dim() == 3
        assert enc.basis().shape == (12, 3)
        assert enc.mean().shape == (12, 1)

    def test_rejects_a_non_expansion(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="must satisfy ExpansionBasisProtocol"):
            KLEEncoder(object())  # type: ignore[arg-type]

    def test_the_fitted_basis_rejects_a_non_fit(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="must be a SnapshotBasis"):
            FittedExpansionBasis(object(), bkd)  # type: ignore[arg-type]


class TestProjection:
    """encode must be the projection onto the wrapped basis."""

    def test_roundtrip_is_exact_at_full_rank(self, bkd: Backend[Array]) -> None:
        """Centering costs one mode, so full rank is nsamples - 1."""
        data = _centered(bkd)
        enc = KLEEncoder(_fitted(bkd, nterms=7))
        bkd.assert_allclose(enc.decode(enc.encode(data)), data, atol=1e-12)

    def test_is_idempotent_when_truncated(self, bkd: Backend[Array]) -> None:
        """Re-encoding a decoded latent must return it: that is what
        makes it a projection rather than merely a linear map."""
        data = _centered(bkd)
        enc = KLEEncoder(_fitted(bkd, nterms=4))
        latents = enc.encode(data)
        bkd.assert_allclose(enc.encode(enc.decode(latents)), latents, atol=1e-12)

    def test_truncation_error_decreases_with_more_modes(
        self, bkd: Backend[Array]
    ) -> None:
        data = _centered(bkd)
        errors = []
        for nterms in (2, 4, 7):
            enc = KLEEncoder(_fitted(bkd, nterms=nterms))
            residual = enc.decode(enc.encode(data)) - data
            errors.append(bkd.to_float(bkd.norm(residual)))
        assert errors[0] > errors[1] > errors[2]

    def test_decode_uses_the_unweighted_basis(self, bkd: Backend[Array]) -> None:
        """A latent is a coordinate, so no sqrt(eigenvalue) enters."""
        fitted = _fitted(bkd)
        enc = KLEEncoder(fitted)
        latents = bkd.ones((fitted.nterms(), 1))
        bkd.assert_allclose(
            enc.decode(latents),
            fitted.eigenvectors() @ latents + fitted.mean_field()[:, None],
            rtol=1e-12,
        )


class TestMetric:
    def test_euclidean_metric_matches_no_metric(self, bkd: Backend[Array]) -> None:
        data = _centered(bkd)
        fitted = _fitted(bkd)
        bare = KLEEncoder(fitted).encode(data)
        explicit = KLEEncoder(fitted, EuclideanInnerProduct(12, bkd)).encode(data)
        bkd.assert_allclose(bare, explicit, rtol=1e-12)

    def test_metric_changes_the_projection(self, bkd: Backend[Array]) -> None:
        """A weighted projection is a different question."""
        data = _centered(bkd)
        fitted = _fitted(bkd)
        weights = bkd.asarray(np.linspace(0.5, 2.0, 12))
        weighted = KLEEncoder(fitted, DiagonalInnerProduct(weights, bkd)).encode(data)
        assert not bkd.allclose(weighted, KLEEncoder(fitted).encode(data))

    def test_rejects_a_metric_of_the_wrong_size(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="defined on"):
            KLEEncoder(_fitted(bkd), EuclideanInnerProduct(5, bkd))


class TestLognormalHasNoEncoder:
    """A lognormal expansion decodes through exp(), which no linear
    projection inverts, so construction is refused."""

    def test_refuses_construction(self, bkd: Backend[Array]) -> None:
        expansion = _LognormalExpansion(_orthonormal(bkd, 12, 3), bkd.zeros((12,)), bkd)
        with pytest.raises(ValueError, match="exponentiates"):
            KLEEncoder(expansion)

    def test_the_same_basis_without_the_flag_is_accepted(
        self, bkd: Backend[Array]
    ) -> None:
        expansion = _ArrayExpansion(_orthonormal(bkd, 12, 3), bkd.zeros((12,)), bkd)
        assert KLEEncoder(expansion).latent_dim() == 3


class TestDecodeStd:
    """Variance propagation, and the assumption it rests on."""

    def _encoder(self, bkd: Backend[Array]) -> tuple[Array, KLEEncoder[Array]]:
        basis = _orthonormal(bkd, 10, 3, seed=42)
        return basis, KLEEncoder(_ArrayExpansion(basis, bkd.zeros((10,)), bkd))

    def test_matches_explicit_variance_propagation(self, bkd: Backend[Array]) -> None:
        basis, enc = self._encoder(bkd)
        std = bkd.asarray(np.abs(np.random.RandomState(7).standard_normal((3, 5))))
        bkd.assert_allclose(
            enc.decode_std(std), bkd.sqrt((basis**2) @ (std**2)), atol=1e-12
        )

    def test_zero_std_decodes_to_zero(self, bkd: Backend[Array]) -> None:
        _, enc = self._encoder(bkd)
        bkd.assert_allclose(
            enc.decode_std(bkd.zeros((3, 1))), bkd.zeros((10, 1)), atol=1e-14
        )

    def test_is_nonnegative(self, bkd: Backend[Array]) -> None:
        _, enc = self._encoder(bkd)
        std = bkd.asarray(np.abs(np.random.RandomState(7).standard_normal((3, 5))))
        assert bkd.to_bool(bkd.all(enc.decode_std(std) >= 0.0))

    def test_carries_no_mean_shift(self, bkd: Backend[Array]) -> None:
        """A standard deviation is a spread, not a location."""
        basis = _orthonormal(bkd, 10, 3, seed=42)
        std = bkd.asarray(np.abs(np.random.RandomState(1).standard_normal((3, 4))))
        results = [
            KLEEncoder(
                _ArrayExpansion(basis, bkd.full((10,), mean_value), bkd)
            ).decode_std(std)
            for mean_value in (0.0, 5.0)
        ]
        bkd.assert_allclose(results[0], results[1], atol=0.0)


class TestSharesRatherThanCopies:
    def test_basis_is_the_wrapped_one(self, bkd: Backend[Array]) -> None:
        fitted = _fitted(bkd)
        bkd.assert_allclose(KLEEncoder(fitted).basis(), fitted.eigenvectors(), atol=0.0)

    def test_wrapped_expansion_is_reachable(self, bkd: Backend[Array]) -> None:
        fitted = _fitted(bkd)
        assert KLEEncoder(fitted).kle() is fitted


class TestIsometry:
    r"""Whether a coefficient residual may be read as a field error.

    Computed from the basis and the metric rather than asserted, because
    the protocol promises nothing about orthonormality and the encoder
    may be handed a metric the basis was not built in.
    """

    def _arbitrary(self, bkd: Backend[Array]) -> _ArrayExpansion[Array]:
        rng = np.random.RandomState(3)
        return _ArrayExpansion(
            bkd.asarray(rng.standard_normal((12, 3))), bkd.zeros((12,)), bkd
        )

    def test_m_pod_basis_is_an_isometry(self, bkd: Backend[Array]) -> None:
        metric = DiagonalInnerProduct(bkd.asarray(np.linspace(0.5, 3.0, 12)), bkd)
        enc = fit_kle_encoder(_centered(bkd), bkd, latent_dim=4, metric=metric)
        assert enc.is_isometry()
        assert enc.orthonormality_drift() < 1e-12

    def test_euclidean_basis_is_an_isometry(self, bkd: Backend[Array]) -> None:
        assert KLEEncoder(_fitted(bkd)).is_isometry()

    def test_arbitrary_basis_is_not(self, bkd: Backend[Array]) -> None:
        enc = KLEEncoder(self._arbitrary(bkd))
        assert not enc.is_isometry()
        assert enc.orthonormality_drift() > 1.0

    def test_mismatched_metric_is_not_an_isometry(self, bkd: Backend[Array]) -> None:
        """A basis built Euclidean and paired with a weighted metric is
        not orthonormal in that metric, so encode is not a projection."""
        weights = bkd.asarray(np.linspace(0.5, 3.0, 12))
        enc = KLEEncoder(_fitted(bkd), DiagonalInnerProduct(weights, bkd))
        assert not enc.is_isometry()

    def test_tolerance_is_honored(self, bkd: Backend[Array]) -> None:
        assert KLEEncoder(self._arbitrary(bkd), orthonormality_tol=1e3).is_isometry()

    def test_agrees_with_the_shared_drift_helper(self, bkd: Backend[Array]) -> None:
        """One definition of orthonormality, checked the same way everywhere."""
        metric = DiagonalInnerProduct(bkd.asarray(np.linspace(0.5, 3.0, 12)), bkd)
        enc = fit_kle_encoder(_centered(bkd), bkd, latent_dim=4, metric=metric)
        bkd.assert_allclose(
            bkd.asarray([enc.orthonormality_drift()]),
            bkd.asarray([m_orthonormality_drift(enc.basis(), metric, bkd)]),
        )


class TestFitKLEEncoder:
    """The one-call path, and the seams it leaves injectable."""

    def _data(self, bkd: Backend[Array]) -> Array:
        return bkd.asarray(np.random.RandomState(0).standard_normal((12, 8)))

    def test_matches_building_the_two_steps_by_hand(self, bkd: Backend[Array]) -> None:
        """A convenience, not a different computation."""
        data = self._data(bkd)
        by_hand = KLEEncoder(
            FittedExpansionBasis(fit_snapshot_basis(data, bkd, nterms=4), bkd)
        )
        bkd.assert_allclose(
            fit_kle_encoder(data, bkd, latent_dim=4).basis(),
            by_hand.basis(),
            rtol=1e-12,
        )

    def test_truncates_by_variance_fraction(self, bkd: Backend[Array]) -> None:
        data = self._data(bkd)
        assert (
            fit_kle_encoder(data, bkd, variance_fraction=0.5).latent_dim()
            < fit_kle_encoder(data, bkd).latent_dim()
        )

    def test_rejects_latent_dim_with_variance_fraction(
        self, bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="not both"):
            fit_kle_encoder(self._data(bkd), bkd, latent_dim=3, variance_fraction=0.5)

    def test_centers_by_default(self, bkd: Backend[Array]) -> None:
        data = self._data(bkd)
        enc = fit_kle_encoder(data, bkd, latent_dim=3)
        bkd.assert_allclose(enc.mean()[:, 0], bkd.mean(data, axis=1), rtol=1e-12)

    def test_uncentered_has_a_zero_mean(self, bkd: Backend[Array]) -> None:
        enc = fit_kle_encoder(self._data(bkd), bkd, latent_dim=3, center=False)
        bkd.assert_allclose(enc.mean(), bkd.zeros((12, 1)), atol=0.0)

    def test_metric_reaches_the_basis(self, bkd: Backend[Array]) -> None:
        data = self._data(bkd)
        metric = DiagonalInnerProduct(bkd.asarray(np.linspace(0.5, 2.0, 12)), bkd)
        enc = fit_kle_encoder(data, bkd, latent_dim=3, metric=metric)
        assert m_orthonormality_drift(enc.basis(), metric, bkd) < 1e-10
        assert enc.metric() is metric

    def test_eigensolver_is_injectable(self, bkd: Backend[Array]) -> None:
        data = self._data(bkd)
        default = fit_kle_encoder(data, bkd, latent_dim=3)
        gram = fit_kle_encoder(
            data, bkd, latent_dim=3, eigensolver=MethodOfSnapshotsSolver(bkd)
        )
        bkd.assert_allclose(gram.basis(), default.basis(), rtol=1e-6, atol=1e-8)

    def test_the_fit_and_its_spectrum_are_reachable(self, bkd: Backend[Array]) -> None:
        data = self._data(bkd)
        fitted = fit_snapshot_basis(data, bkd, nterms=3)
        expansion = fit_kle_encoder(data, bkd, latent_dim=3).kle()
        assert isinstance(expansion, FittedExpansionBasis)
        bkd.assert_allclose(expansion.eigenvalues(), fitted.eigenvalues, rtol=1e-12)
        bkd.assert_allclose(
            expansion.singular_values(), fitted.singular_values, rtol=1e-12
        )
        assert expansion.snapshot_basis().nterms() == 3


class TestDecodingAtSelectedStates:
    """``decode_at`` and ``decode_to_sink``, without a full field."""

    def _encoder(self, bkd: Backend[Array], nstates: int = 400) -> KLEEncoder[Array]:
        mean = bkd.asarray(np.random.RandomState(1).standard_normal(nstates))
        return KLEEncoder(_ArrayExpansion(_orthonormal(bkd, nstates, 5), mean, bkd))

    def _latents(self, bkd: Backend[Array], nsamples: int, nterms: int = 5) -> Array:
        return bkd.asarray(np.random.RandomState(2).standard_normal((nterms, nsamples)))

    def test_matches_decoding_then_subscripting(self, bkd: Backend[Array]) -> None:
        encoder = self._encoder(bkd)
        latents = self._latents(bkd, 3)
        rows = [0, 311, 7, 1]
        bkd.assert_allclose(
            encoder.decode_at(latents, rows),
            encoder.decode(latents)[bkd.asarray(rows, dtype=bkd.index_dtype()), :],
            atol=0.0,
        )

    def test_the_order_given_is_the_order_returned(self, bkd: Backend[Array]) -> None:
        encoder = self._encoder(bkd)
        latents = self._latents(bkd, 2)
        full = encoder.decode(latents)
        got = encoder.decode_at(latents, [311, 0])
        bkd.assert_allclose(got[0], full[311], atol=0.0)
        bkd.assert_allclose(got[1], full[0], atol=0.0)

    def test_a_repeated_state_is_returned_twice(self, bkd: Backend[Array]) -> None:
        got = self._encoder(bkd).decode_at(self._latents(bkd, 2), [9, 9])
        assert got.shape == (2, 2)
        bkd.assert_allclose(got[0], got[1], atol=0.0)

    def test_an_out_of_range_state_raises(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="out of range"):
            self._encoder(bkd).decode_at(self._latents(bkd, 2), [0, 400])

    def test_decoding_to_a_sink_matches_decoding(self, bkd: Backend[Array]) -> None:
        encoder = self._encoder(bkd)
        latents = self._latents(bkd, 6)
        written = encoder.decode_to_sink(latents, ArrayBasisSink(400, 6, bkd))
        bkd.assert_allclose(written.to_array(), encoder.decode(latents), atol=0.0)

    @pytest.mark.parametrize("max_bytes", [1 << 8, 1 << 14, None])
    def test_the_block_size_does_not_change_the_fields(
        self, bkd: Backend[Array], max_bytes: int | None
    ) -> None:
        encoder = self._encoder(bkd)
        latents = self._latents(bkd, 6)
        written = encoder.decode_to_sink(
            latents, ArrayBasisSink(400, 6, bkd), max_bytes=max_bytes
        )
        bkd.assert_allclose(written.to_array(), encoder.decode(latents), atol=1e-14)

    def test_a_memmap_sink_holds_the_fields(
        self, bkd: Backend[Array], tmp_path: str
    ) -> None:
        encoder = self._encoder(bkd)
        latents = self._latents(bkd, 6)
        written = encoder.decode_to_sink(
            latents,
            MemmapBasisSink(os.path.join(str(tmp_path), "fields.dat"), 400, 6, bkd),
        )
        expected = encoder.decode(latents)
        bkd.assert_allclose(written.to_array(), expected, atol=0.0)
        bkd.assert_allclose(
            written.rows([0, 399, 7]),
            expected[bkd.asarray([0, 399, 7], dtype=bkd.index_dtype()), :],
            atol=0.0,
        )

    def test_a_sink_sized_for_the_wrong_state_count_raises(
        self, bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="states"):
            self._encoder(bkd).decode_to_sink(
                self._latents(bkd, 6), ArrayBasisSink(401, 6, bkd)
            )

    def test_a_sink_sized_for_the_wrong_field_count_raises(
        self, bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="fields to write"):
            self._encoder(bkd).decode_to_sink(
                self._latents(bkd, 6), ArrayBasisSink(400, 4, bkd)
            )

    def test_latents_of_the_wrong_height_are_rejected(
        self, bkd: Backend[Array]
    ) -> None:
        with pytest.raises(ValueError, match="terms"):
            self._encoder(bkd).decode_to_sink(
                self._latents(bkd, 6, nterms=3), ArrayBasisSink(400, 6, bkd)
            )

    def test_decoding_to_a_sink_does_not_hold_every_field(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        """Peak allocation is the only thing that tells a blockwise
        decode from one that decodes everything and writes it at once.

        Numpy only: the torch allocator caches, so tracemalloc does not
        see tensor storage.
        """
        bkd = numpy_bkd
        nstates, nfields = 4000, 20
        encoder = self._encoder(bkd, nstates=nstates)
        latents = self._latents(bkd, nfields)
        budget = 1 << 12
        tracemalloc.start()
        try:
            encoder.decode_to_sink(
                latents, ArrayBasisSink(nstates, nfields, bkd), max_bytes=budget
            )
            peak = int(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        sink_bytes = nstates * nfields * 8
        assert peak - sink_bytes < 16 * budget

    def test_1d_latents_are_rejected(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="2D"):
            self._encoder(bkd).decode_at(bkd.zeros((5,)), [0])


class TestTheDriftCheckWithAStreamedBasis:
    """Orthonormality is checkable without holding the basis.

    ``V^T M V`` contracts over rows, so it accumulates over row blocks
    whenever the metric acts on a block without reaching outside it.
    Both conditions are tested, including the one where they do not
    hold and the check must fall back rather than silently drop the
    terms straddling each boundary.
    """

    def _pair(
        self,
        bkd: Backend[Array],
        tmp_path: str,
        metric: InnerProductProtocol[Array] | None = None,
        nstates: int = 400,
        nterms: int = 5,
    ) -> tuple[KLEEncoder[Array], KLEEncoder[Array]]:
        """The same basis, held as an array and as a memmap."""
        basis = _orthonormal(bkd, nstates, nterms)
        mean = bkd.zeros((nstates,))
        sink = MemmapBasisSink(
            os.path.join(str(tmp_path), "b.dat"), nstates, nterms, bkd
        )
        for start in range(0, nstates, 37):
            stop = min(start + 37, nstates)
            sink.write(slice(start, stop), basis[start:stop, :])
        streamed = sink.finalize()
        return (
            KLEEncoder(_ArrayExpansion(basis, mean, bkd), metric),
            KLEEncoder(_OperatorExpansion(streamed, mean, bkd), metric),
        )

    def test_a_streamed_basis_gives_the_same_drift(
        self, bkd: Backend[Array], tmp_path: str
    ) -> None:
        resident, streamed = self._pair(bkd, tmp_path)
        bkd.assert_allclose(
            bkd.asarray([streamed.orthonormality_drift()]),
            bkd.asarray([resident.orthonormality_drift()]),
            atol=1e-14,
        )
        assert streamed.is_isometry() == resident.is_isometry()

    def test_a_diagonal_metric_also_accumulates(
        self, bkd: Backend[Array], tmp_path: str
    ) -> None:
        weights = bkd.asarray(np.random.RandomState(4).uniform(0.5, 2.0, 400))
        resident, streamed = self._pair(
            bkd, tmp_path, DiagonalInnerProduct(weights, bkd)
        )
        bkd.assert_allclose(
            bkd.asarray([streamed.orthonormality_drift()]),
            bkd.asarray([resident.orthonormality_drift()]),
            rtol=1e-12,
        )

    def test_a_coupled_metric_falls_back_rather_than_approximating(
        self, bkd: Backend[Array], tmp_path: str
    ) -> None:
        """A mass matrix reaches outside the block, so blocks are wrong."""
        nstates = 400
        mass = diags(
            [
                np.full(nstates - 1, 0.5),
                np.full(nstates, 2.0),
                np.full(nstates - 1, 0.5),
            ],
            [-1, 0, 1],
        )
        resident, streamed = self._pair(bkd, tmp_path, MassInnerProduct(mass, bkd))
        bkd.assert_allclose(
            bkd.asarray([streamed.orthonormality_drift()]),
            bkd.asarray([resident.orthonormality_drift()]),
            rtol=1e-12,
        )
