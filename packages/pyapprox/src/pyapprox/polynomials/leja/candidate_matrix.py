"""The weighted candidates-by-basis matrix the Leja and Fekete samplers factor.

Rows are candidate samples, columns basis functions, each row scaled by
the square root of the candidate's weight. Weights change in two ways
the samplers must follow without refactoring:

- ``reweight``: a new weighting (e.g. switching to a density, or an
  adaptive weighting from function values);
- ``extend_basis``: more basis functions; weightings that depend on the
  basis (the inverse Christoffel function) change with it, a fixed
  density does not.

Both return the row scale ``s = sqrt(w_new / w_old)`` that turns the old
weighted matrix into the new one (and ``extend_basis`` also the new
weighted columns), so a factorizer can rescale its factors in place of
starting over.
"""

from typing import Generic, Optional, Tuple

from pyapprox.util.backends.protocols import Array, Backend

from .protocols import LejaBasisProtocol, LejaWeightingProtocol


class WeightedCandidateMatrix(Generic[Array]):
    """``diag(sqrt(w)) @ basis(candidates)``, kept up to date.

    Parameters
    ----------
    bkd : Backend
        Computational backend.
    basis : LejaBasisProtocol
        The basis; ``basis(candidates)`` has shape (ncandidates, nterms).
    candidate_samples : Array
        Shape (nvars, ncandidates).
    weighting : LejaWeightingProtocol, optional
        ``weighting(candidates, basis_matrix)`` -> (ncandidates, 1)
        positive weights; None for unit weights.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        basis: LejaBasisProtocol[Array],
        candidate_samples: Array,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
    ) -> None:
        self._bkd = bkd
        self._basis = basis
        self._candidates = candidate_samples
        self._weighting = weighting
        self._basis_mat = basis(candidate_samples)
        self._sqrt_w = self._sqrt_weights(weighting, self._basis_mat)

    def _sqrt_weights(
        self, weighting: Optional[LejaWeightingProtocol[Array]], basis_mat: Array
    ) -> Array:
        bkd = self._bkd
        if weighting is None:
            return bkd.ones((int(basis_mat.shape[0]),), dtype=basis_mat.dtype)
        weights = weighting(self._candidates, basis_mat)
        weights = weights[:, 0] if weights.ndim == 2 else weights
        if bkd.to_float(bkd.min(weights)) <= 0.0:
            raise ValueError("weights must be positive")
        return bkd.sqrt(weights)

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def candidates(self) -> Array:
        return self._candidates

    def ncandidates(self) -> int:
        return int(self._candidates.shape[1])

    def nterms(self) -> int:
        return int(self._basis_mat.shape[1])

    def basis_matrix(self) -> Array:
        """Unweighted, shape (ncandidates, nterms)."""
        return self._basis_mat

    def sqrt_weights(self) -> Array:
        """Shape (ncandidates,)."""
        return self._sqrt_w

    def matrix(self) -> Array:
        """Weighted, shape (ncandidates, nterms)."""
        return self._sqrt_w[:, None] * self._basis_mat

    def reweight(self, weighting: Optional[LejaWeightingProtocol[Array]]) -> Array:
        """Switch to ``weighting``; return the row scale old -> new, (ncandidates,)."""
        new = self._sqrt_weights(weighting, self._basis_mat)
        scale = new / self._sqrt_w
        self._sqrt_w, self._weighting = new, weighting
        return scale

    def extend_basis(
        self, basis: LejaBasisProtocol[Array], rtol: float = 1e-12
    ) -> Tuple[Array, Array]:
        """Switch to a larger basis whose leading functions are the current ones.

        The weights are recomputed with the current weighting on the new
        basis matrix. Returns the row scale old -> new weights,
        (ncandidates,), and the new columns weighted with the new weights,
        (ncandidates, nnew).

        Raises
        ------
        ValueError
            If the new basis has fewer functions or its leading functions
            differ from the current ones at the candidates.
        """
        bkd = self._bkd
        new_mat = basis(self._candidates)
        nold = self.nterms()
        if int(new_mat.shape[1]) < nold:
            raise ValueError(
                f"the new basis has {int(new_mat.shape[1])} functions, "
                f"fewer than {nold}"
            )
        lead = new_mat[:, :nold]
        diff = bkd.to_float(bkd.max(bkd.abs(lead - self._basis_mat)))
        size = bkd.to_float(bkd.max(bkd.abs(self._basis_mat)))
        if diff > rtol * max(size, 1.0):
            raise ValueError(
                "the new basis must extend the current one: its leading "
                f"{nold} functions differ at the candidates by {diff:.1e}"
            )
        new_sqrt = self._sqrt_weights(self._weighting, new_mat)
        scale = new_sqrt / self._sqrt_w
        self._basis, self._basis_mat, self._sqrt_w = basis, new_mat, new_sqrt
        return scale, new_sqrt[:, None] * new_mat[:, nold:]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(ncandidates={self.ncandidates()}, "
            f"nterms={self.nterms()}, weighting={type(self._weighting).__name__})"
        )
