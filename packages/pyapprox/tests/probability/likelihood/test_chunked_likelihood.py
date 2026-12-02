"""Tests for ChunkedVectorizedLogLikelihood.

Chunking only partitions the observation columns, so for every chunk
count the result must equal the wrapped likelihood's own
``logpdf_vectorized`` on the whole table.
"""

from typing import Callable

import numpy as np
import pytest

from pyapprox.evaluation.parallel.config import SequentialBackend
from pyapprox.probability.covariance import DenseCholeskyCovarianceOperator
from pyapprox.probability.likelihood.chunked import (
    ChunkedVectorizedLogLikelihood,
)
from pyapprox.probability.likelihood.gaussian import (
    DiagonalGaussianLogLikelihood,
    GaussianLogLikelihood,
)
from pyapprox.probability.protocols.likelihood import (
    VectorizedLogLikelihoodProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend

NOBS = 3
NMODEL = 5
NOBS_SAMPLES = 7


def _diagonal(bkd: Backend[Array]) -> DiagonalGaussianLogLikelihood[Array]:
    return DiagonalGaussianLogLikelihood(bkd.asarray([0.01, 0.02, 0.05]), bkd)


def _correlated(bkd: Backend[Array]) -> GaussianLogLikelihood[Array]:
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.03, 0.005], [0.0, 0.005, 0.02]])
    return GaussianLogLikelihood(
        DenseCholeskyCovarianceOperator(bkd.asarray(cov), bkd), bkd
    )


def _data(bkd: Backend[Array]) -> tuple[Array, Array]:
    rng = np.random.default_rng(3)
    model = bkd.asarray(rng.standard_normal((NOBS, NMODEL)))
    obs = bkd.asarray(rng.standard_normal((NOBS, NOBS_SAMPLES)))
    return model, obs


class TestChunkedVectorizedLogLikelihood:
    @pytest.mark.parametrize("nchunks", [1, 3, NOBS_SAMPLES, 10])
    @pytest.mark.parametrize("make", [_diagonal, _correlated])
    def test_matches_unchunked(
        self,
        bkd: Backend[Array],
        nchunks: int,
        make: Callable[[Backend[Array]], VectorizedLogLikelihoodProtocol[Array]],
    ) -> None:
        inner = make(bkd)
        chunked = ChunkedVectorizedLogLikelihood(inner, SequentialBackend(), nchunks)
        model, obs = _data(bkd)
        result = chunked.logpdf_vectorized(model, obs)
        assert result.shape == (NMODEL, NOBS_SAMPLES)
        bkd.assert_allclose(result, inner.logpdf_vectorized(model, obs), rtol=1e-12)

    def test_process_pool_matches_unchunked(self, numpy_bkd: Backend[Array]) -> None:
        pytest.importorskip("joblib")
        from pyapprox.evaluation.parallel.futures_backend import FuturesBackend

        bkd = numpy_bkd
        inner = _diagonal(bkd)
        chunked = ChunkedVectorizedLogLikelihood(inner, FuturesBackend(n_jobs=2), 3)
        model, obs = _data(bkd)
        bkd.assert_allclose(
            chunked.logpdf_vectorized(model, obs),
            inner.logpdf_vectorized(model, obs),
            rtol=1e-12,
        )

    def test_satisfies_vectorized_protocol(self, bkd: Backend[Array]) -> None:
        chunked = ChunkedVectorizedLogLikelihood(_diagonal(bkd), SequentialBackend(), 2)
        assert isinstance(chunked, VectorizedLogLikelihoodProtocol)
        assert chunked.nchunks() == 2
        assert chunked.bkd() is bkd
        assert "nchunks=2" in repr(chunked)

    def test_rejects_nonpositive_nchunks(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="nchunks"):
            ChunkedVectorizedLogLikelihood(_diagonal(bkd), SequentialBackend(), 0)

    def test_rejects_1d_input(self, bkd: Backend[Array]) -> None:
        chunked = ChunkedVectorizedLogLikelihood(_diagonal(bkd), SequentialBackend(), 2)
        model, obs = _data(bkd)
        with pytest.raises(ValueError, match="2D"):
            chunked.logpdf_vectorized(model, obs[:, 0])

    def test_rejects_non_likelihood(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="VectorizedLogLikelihoodProtocol"):
            ChunkedVectorizedLogLikelihood(object(), SequentialBackend(), 2)  # type: ignore[arg-type]

    def test_rejects_non_mapper(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ChunkMapProtocol"):
            ChunkedVectorizedLogLikelihood(_diagonal(bkd), object(), 2)  # type: ignore[arg-type]
