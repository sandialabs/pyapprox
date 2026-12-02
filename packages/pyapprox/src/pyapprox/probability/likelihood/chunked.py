"""
Vectorized log-likelihood evaluated in chunks of observations.

``ChunkedVectorizedLogLikelihood`` wraps any vectorized log-likelihood,
splits the observation samples into chunks and evaluates the chunks
through an injected mapper, so the caller chooses how they run
(sequentially, in a process pool, ...).
"""

from typing import Any, Callable, Generic, Protocol, Sequence, runtime_checkable

from numpy.typing import NDArray

from pyapprox.probability.protocols.likelihood import (
    VectorizedLogLikelihoodProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class ChunkMapProtocol(Protocol):
    """Applies a function to every item, possibly in parallel.

    Any backend in ``pyapprox.evaluation.parallel`` satisfies it
    (``SequentialBackend``, ``FuturesBackend``, ``JoblibBackend``,
    ``MpireBackend``). Process-based mappers pickle the function and the
    items, which are NumPy arrays.
    """

    def map(
        self,
        func: Callable[[NDArray[Any]], NDArray[Any]],
        items: Sequence[NDArray[Any]],
        n_jobs: int = -1,
    ) -> Sequence[NDArray[Any]]:
        """Return ``[func(item) for item in items]`` in input order."""
        ...


class _ChunkEvaluator(Generic[Array]):
    """Evaluates the wrapped likelihood on one chunk of observations.

    A class rather than a closure so that process-based mappers can
    pickle it.
    """

    def __init__(
        self,
        likelihood: VectorizedLogLikelihoodProtocol[Array],
        model_outputs: NDArray[Any],
    ) -> None:
        self._likelihood = likelihood
        self._model_outputs = model_outputs

    def __call__(self, observations: NDArray[Any]) -> NDArray[Any]:
        bkd = self._likelihood.bkd()
        values = self._likelihood.logpdf_vectorized(
            bkd.asarray(self._model_outputs), bkd.asarray(observations)
        )
        return bkd.to_numpy(values)


class ChunkedVectorizedLogLikelihood(Generic[Array]):
    """
    Vectorized log-likelihood evaluated over chunks of observations.

    Splits the observation samples (columns) into ``nchunks`` contiguous
    chunks, evaluates ``likelihood.logpdf_vectorized`` on each through
    ``mapper`` and joins the results along the observation axis.

    Arrays cross the mapper as NumPy arrays, so the result is not
    differentiable through with respect to the model outputs or the
    observations.

    Parameters
    ----------
    likelihood : VectorizedLogLikelihoodProtocol[Array]
        Likelihood whose ``logpdf_vectorized`` returns the full table,
        shape ``(n_model_samples, n_obs_samples)``.
    mapper : ChunkMapProtocol
        Runs the chunks, e.g. ``SequentialBackend()`` or
        ``FuturesBackend(n_jobs=4)`` from ``pyapprox.evaluation.parallel``.
    nchunks : int
        Number of chunks. Fewer chunks are used when there are fewer
        observation samples.

    Raises
    ------
    TypeError
        If ``likelihood`` or ``mapper`` does not satisfy its protocol.
    ValueError
        If ``nchunks`` is less than 1.
    """

    def __init__(
        self,
        likelihood: VectorizedLogLikelihoodProtocol[Array],
        mapper: ChunkMapProtocol,
        nchunks: int,
    ) -> None:
        if not isinstance(likelihood, VectorizedLogLikelihoodProtocol):
            raise TypeError(
                "likelihood must satisfy VectorizedLogLikelihoodProtocol, "
                f"got {type(likelihood).__name__}"
            )
        if not isinstance(mapper, ChunkMapProtocol):
            raise TypeError(
                f"mapper must satisfy ChunkMapProtocol, got {type(mapper).__name__}"
            )
        if nchunks < 1:
            raise ValueError(f"nchunks must be at least 1, got {nchunks}")
        self._likelihood = likelihood
        self._mapper = mapper
        self._nchunks = nchunks
        self._bkd = likelihood.bkd()

    def bkd(self) -> Backend[Array]:
        """Return the backend of the wrapped likelihood."""
        return self._bkd

    def nchunks(self) -> int:
        """Return the requested number of chunks."""
        return self._nchunks

    def logpdf_vectorized(self, model_outputs: Array, observations: Array) -> Array:
        """
        Log-likelihood of every observation sample for every model sample.

        Parameters
        ----------
        model_outputs : Array
            Model predictions. Shape: (nobs, n_model_samples)
        observations : Array
            Observed data. Shape: (nobs, n_obs_samples)

        Returns
        -------
        Array
            Log-likelihood values. Shape: (n_model_samples, n_obs_samples)

        Raises
        ------
        ValueError
            If either input is not 2D.
        """
        if model_outputs.ndim != 2 or observations.ndim != 2:
            raise ValueError(
                "model_outputs and observations must be 2D, got "
                f"{model_outputs.ndim}D and {observations.ndim}D"
            )
        bkd = self._bkd
        nobs_samples = observations.shape[1]
        chunk_size = -(-nobs_samples // self._nchunks)
        chunks = [
            bkd.to_numpy(observations[:, start : start + chunk_size])
            for start in range(0, nobs_samples, chunk_size)
        ]
        evaluator: _ChunkEvaluator[Array] = _ChunkEvaluator(
            self._likelihood, bkd.to_numpy(model_outputs)
        )
        results = self._mapper.map(evaluator, chunks)
        return bkd.concatenate([bkd.asarray(r) for r in results], axis=1)

    def __repr__(self) -> str:
        return (
            f"ChunkedVectorizedLogLikelihood("
            f"likelihood={type(self._likelihood).__name__}, "
            f"nchunks={self._nchunks})"
        )
