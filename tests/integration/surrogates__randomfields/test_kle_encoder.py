"""The KLEs of ``randomfields`` read by the encoder of ``surrogates``.

The encoder owns the protocol it reads; these tests check that the
random-field expansions satisfy it structurally, and that the
capabilities it asks for by ``isinstance`` -- an operator-backed basis,
an exponentiation flag -- are found on the real classes.
"""

import os

import numpy as np
import pytest

from pyapprox.kernels.matern import ExponentialKernel
from pyapprox.linalg.lowrank.basis_sinks import MemmapBasisSink
from pyapprox.randomfields.empirical_kle import empirical_kle
from pyapprox.randomfields.mesh_kle import MeshKLE
from pyapprox.randomfields.precomputed_kle import PrecomputedKLE
from pyapprox.surrogates.reduction.encoder import (
    ExpansionBasisProtocol,
    KLEEncoder,
    fit_kle_encoder,
)
from pyapprox.util.backends.protocols import Array, Backend


def _data(bkd: Backend[Array]) -> Array:
    return bkd.asarray(np.random.RandomState(0).standard_normal((12, 8)))


def _mesh_kle(bkd: Backend[Array]) -> MeshKLE[Array]:
    coords = bkd.asarray(np.linspace(0.0, 1.0, 20)[None, :])
    kernel = ExponentialKernel(bkd.asarray([0.3]), (0.01, 10.0), 1, bkd)
    return MeshKLE(coords, kernel, sigma=1.0, nterms=4, bkd=bkd)


class TestTheKLEsSatisfyTheEncodersProtocol:
    def test_empirical_kle(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_data(bkd), bkd, nterms=4)
        assert isinstance(kle, ExpansionBasisProtocol)
        assert KLEEncoder(kle).latent_dim() == 4

    def test_mesh_kle(self, bkd: Backend[Array]) -> None:
        kle = _mesh_kle(bkd)
        assert isinstance(kle, ExpansionBasisProtocol)
        enc = KLEEncoder(kle)
        bkd.assert_allclose(enc.basis(), kle.eigenvectors(), atol=0.0)


class TestAgreement:
    def test_fit_kle_encoder_matches_the_empirical_kle(
        self, bkd: Backend[Array]
    ) -> None:
        """One fit, read two ways: the bases and means are the same."""
        data = _data(bkd)
        by_kle = KLEEncoder(empirical_kle(data, bkd, nterms=4))
        by_fit = fit_kle_encoder(data, bkd, latent_dim=4)
        bkd.assert_allclose(by_fit.basis(), by_kle.basis(), rtol=1e-12)
        bkd.assert_allclose(by_fit.mean(), by_kle.mean(), rtol=1e-12)

    def test_decode_is_not_the_generative_call(self, bkd: Backend[Array]) -> None:
        """The generative side scales by sqrt(eigenvalue), because its
        argument is a standardized coefficient, not a coordinate."""
        kle = empirical_kle(_data(bkd), bkd, nterms=4)
        latents = bkd.ones((4, 1))
        assert not bkd.allclose(KLEEncoder(kle).decode(latents), kle(latents))


class TestCapabilitiesFoundOnTheRealClasses:
    def test_a_lognormal_precomputed_kle_is_refused(self, bkd: Backend[Array]) -> None:
        kle = empirical_kle(_data(bkd), bkd, nterms=4, use_log=True)
        with pytest.raises(ValueError, match="exponentiates"):
            KLEEncoder(kle)

    def test_a_streamed_precomputed_kle_keeps_its_operator(
        self, bkd: Backend[Array], tmp_path: str
    ) -> None:
        """The encoder takes ``basis()`` from a KLE that offers one."""
        nstates, nterms = 50, 3
        basis = bkd.asarray(
            np.linalg.qr(np.random.RandomState(1).standard_normal((nstates, nterms)))[0]
        )
        sink = MemmapBasisSink(
            os.path.join(str(tmp_path), "b.dat"), nstates, nterms, bkd
        )
        sink.write(slice(0, nstates), basis)
        streamed = sink.finalize()
        kle = PrecomputedKLE(
            bkd.ones((nterms,)), streamed, bkd.zeros((nstates,)), bkd=bkd
        )
        enc = KLEEncoder(kle)
        assert enc.is_isometry()
        latents = bkd.ones((nterms, 2))
        bkd.assert_allclose(enc.decode(latents), basis @ latents, atol=1e-14)
