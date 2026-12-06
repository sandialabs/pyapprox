"""Candidate rows seeded by a weighted Leja sequence.

:class:`LejaSeededCandidates` proposes the rows of a basis matrix that a
row-pivoted LU selects, plus random rows. It satisfies
``pyapprox.quadrature.compression.CandidateSelectorProtocol``
structurally, so a moment compressor can take it without either package
importing the other.
"""

from typing import Generic

from pyapprox.linalg.pivoted_lu import BlockPivotedLU
from pyapprox.util.backends.protocols import Array, Backend


class LejaSeededCandidates(Generic[Array]):
    r"""The ``nterms`` rows a row-pivoted LU selects, plus random rows.

    The pivots of a partially pivoted LU of the basis matrix are a
    weighted Leja sequence on the rows, near which a positive rule
    matching the basis's moments usually exists.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    oversample : float
        Random rows added, as a multiple of ``nterms``; fewer if the matrix
        has fewer rows left.
    seed : int
        Seed of the random rows.

    Raises
    ------
    ValueError
        If ``oversample`` is negative.
    """

    def __init__(
        self, bkd: Backend[Array], oversample: float = 1.0, seed: int = 0
    ) -> None:
        if oversample < 0.0:
            raise ValueError(f"oversample must be non-negative, got {oversample}")
        self._bkd = bkd
        self._oversample = oversample
        self._seed = seed

    def select(self, values: Array) -> Array:
        """Return sorted candidate row indices of ``values`` (nsamples, nterms)."""
        import numpy as np

        bkd = self._bkd
        nsamples, nterms = int(values.shape[0]), int(values.shape[1])
        factorizer = BlockPivotedLU(bkd, values, atol=0.0, rtol=0.0)
        factorizer.factorize(nterms)
        leja = factorizer.pivots()
        unpicked = bkd.index_update(bkd.arange(nsamples) >= 0, leja, False)
        rest = bkd.nonzero(unpicked)[0]
        nextra = min(int(round(self._oversample * nterms)), int(rest.shape[0]))
        # The host draws positions only; the row indices stay on the device.
        positions = np.random.default_rng(self._seed).choice(
            int(rest.shape[0]), nextra, replace=False
        )
        extra = rest[bkd.asarray(positions.tolist(), dtype=bkd.index_dtype())]
        return bkd.sort(bkd.concatenate([leja, extra]))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(oversample={self._oversample}, seed={self._seed})"
        )
