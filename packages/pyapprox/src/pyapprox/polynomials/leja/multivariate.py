"""Multivariate Leja and Fekete sampling.

These methods select points from a candidate set by pivoted factorization
of the weighted candidates-by-basis matrix
(:class:`~pyapprox.polynomials.leja.candidate_matrix.WeightedCandidateMatrix`).

Key classes:
- LejaSampler: incremental Leja selection by an injected pivoted LU; the
  weights and the basis can change between selections (Christoffel
  weighting as the basis grows) without refactoring
- FeketeSampler: one-shot Fekete selection by pivoted QR
"""

from typing import Generic, Optional

from pyapprox.linalg.pivoted_lu import PivotedLUFactorizer
from pyapprox.linalg.pivoted_qr import PivotedQRFactorizer
from pyapprox.util.backends.protocols import Array, Backend

from .candidate_matrix import WeightedCandidateMatrix
from .protocols import (
    LejaBasisProtocol,
    LejaFactorizerFactoryProtocol,
    LejaFactorizerProtocol,
    LejaWeightingProtocol,
)


class LejaSampler(Generic[Array]):
    """Multivariate Leja sampler using an injected pivoted LU.

    Each new point is the candidate with the largest remaining entry of
    the next column of the weighted candidates-by-basis matrix (partial
    pivoting), i.e. it greedily maximizes the determinant of the
    weighted interpolation matrix.

    The weights and the basis can change between selections:
    :meth:`update_weights` and :meth:`extend_basis` keep the points
    already selected and rescale the factorization (plus, for a larger
    basis, append its new columns) instead of refactoring, so a
    Christoffel-weighted Leja sequence grown with its basis costs one
    factorization overall.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    basis : LejaBasisProtocol[Array]
        Multivariate basis for interpolation.
    candidate_samples : Array
        Candidate sample locations. Shape: (nvars, ncandidates)
    weighting : LejaWeightingProtocol[Array], optional
        Weighting strategy; the rows are scaled by the square roots of
        the weights.
    atol, rtol : float
        Selection stops at a pivot of magnitude below ``atol + rtol`` times
        the largest pivot so far (the weighted matrix is then numerically
        rank deficient on the remaining candidates).
    factorizer : LejaFactorizerFactoryProtocol
        Builds the incremental pivoted LU of the weighted (ncandidates,
        nterms) matrix; :class:`~pyapprox.linalg.pivoted_lu.PivotedLUFactorizer`
        by default.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        basis: LejaBasisProtocol[Array],
        candidate_samples: Array,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        atol: float = 0.0,
        rtol: float = 1e-14,
        factorizer: LejaFactorizerFactoryProtocol[Array] = PivotedLUFactorizer,
    ):
        if not callable(factorizer):
            raise TypeError(
                "factorizer must build an incremental pivoted LU factorizer, got "
                f"{type(factorizer).__name__}"
            )
        self._bkd = bkd
        self._matrix = WeightedCandidateMatrix(bkd, basis, candidate_samples, weighting)
        self._atol = atol
        self._rtol = rtol
        self._make_factorizer = factorizer
        self._init_pivots: Optional[Array] = None
        self._factorizer: Optional[LejaFactorizerProtocol[Array]] = None
        self._nselected = 0

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def candidate_matrix(self) -> WeightedCandidateMatrix[Array]:
        """The weighted candidates-by-basis matrix being factored."""
        return self._matrix

    def nsamples(self) -> int:
        """Return current number of selected samples."""
        return self._nselected

    def ncandidates(self) -> int:
        """Return total number of candidate samples."""
        return self._matrix.ncandidates()

    def set_initial_pivots(self, init_pivots: Array) -> None:
        """Candidate indices to select first, in order (before any sampling)."""
        if self._nselected > 0:
            raise RuntimeError("Cannot set initial pivots after sampling has begun")
        self._init_pivots = init_pivots

    def _ensure_factorizer(self) -> LejaFactorizerProtocol[Array]:
        # Row pivoting selects candidates: factor the (ncandidates, nterms)
        # matrix itself (its transpose would select basis terms).
        if self._factorizer is None:
            factorizer = self._make_factorizer(
                self._bkd,
                self._matrix.matrix(),
                atol=self._atol,
                rtol=self._rtol,
                init_pivots=self._init_pivots,
            )
            if not isinstance(factorizer, LejaFactorizerProtocol):
                raise TypeError(
                    "factorizer must satisfy LejaFactorizerProtocol, got "
                    f"{type(factorizer).__name__}"
                )
            self._factorizer = factorizer
        return self._factorizer

    def sample(self, nsamples: int) -> Array:
        """Select up to ``nsamples`` points in total; return all selected.

        Returns
        -------
        Array
            Selected samples. Shape: (nvars, nsamples)
        """
        if nsamples > self.ncandidates():
            raise ValueError(
                f"Cannot select {nsamples} samples from {self.ncandidates()} candidates"
            )
        factorizer = self._ensure_factorizer()
        if nsamples > self._nselected:
            factorizer.update(nsamples)
            self._nselected = factorizer.npivots()
        return self._matrix.candidates()[:, factorizer.pivots()[:nsamples]]

    def sample_incremental(self, n_new_samples: int) -> Array:
        """Select ``n_new_samples`` more points; return only the new ones."""
        factorizer = self._ensure_factorizer()
        old = self._nselected
        factorizer.update(old + n_new_samples)
        self._nselected = factorizer.npivots()
        return self._matrix.candidates()[:, factorizer.pivots()[old : self._nselected]]

    def update_weights(self, weighting: Optional[LejaWeightingProtocol[Array]]) -> None:
        """Use ``weighting`` for the points selected from now on.

        Points already selected are kept; the factorization is rescaled
        (O(ncandidates x nselected)), not recomputed.
        """
        scale = self._matrix.reweight(weighting)
        if self._factorizer is not None:
            self._factorizer.rescale_rows(scale)

    def extend_basis(self, basis: LejaBasisProtocol[Array]) -> None:
        """Use a larger basis whose leading functions are the current ones.

        The weights are recomputed on the new basis (they change for a
        Christoffel weighting); points already selected are kept, the
        factorization is rescaled and the new weighted columns appended.
        """
        scale, new_columns = self._matrix.extend_basis(basis)
        if self._factorizer is not None:
            self._factorizer.rescale_rows(scale)
            self._factorizer.add_columns(new_columns)

    def get_selected_indices(self) -> Array:
        """Return indices of selected samples from candidate set."""
        return self._ensure_factorizer().pivots()

    def get_all_selected_samples(self) -> Array:
        """Return all currently selected samples."""
        return self._matrix.candidates()[:, self._ensure_factorizer().pivots()]

    def success(self) -> bool:
        """Return True if factorization was successful."""
        return True if self._factorizer is None else self._factorizer.success()

    def termination_message(self) -> str:
        """Return termination status message."""
        if self._factorizer is None:
            return "Factorization not yet started"
        return self._factorizer.termination_message()

    def __repr__(self) -> str:
        return (
            f"LejaSampler(ncandidates={self.ncandidates()}, "
            f"nselected={self.nsamples()})"
        )


class FeketeSampler(Generic[Array]):
    """Fekete point sampler using pivoted QR factorization.

    Fekete sampling selects all points at once (not incrementally)
    using pivoted QR factorization. This finds points that approximately
    maximize the determinant of the interpolation matrix.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    basis : LejaBasisProtocol[Array]
        Multivariate basis for interpolation.
    candidate_samples : Array
        Candidate sample locations. Shape: (nvars, ncandidates)
    weighting : LejaWeightingProtocol[Array], optional
        Weighting strategy.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> import numpy as np
    >>> bkd = NumpyBkd()
    >>> # Assume basis is defined
    >>> candidates = bkd.asarray(np.random.randn(2, 100))
    >>> # sampler = FeketeSampler(bkd, basis, candidates)
    >>> # selected = sampler.sample(20)
    """

    def __init__(
        self,
        bkd: Backend[Array],
        basis: LejaBasisProtocol[Array],
        candidate_samples: Array,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
    ):
        self._bkd = bkd
        self._candidates = candidate_samples
        self._matrix = WeightedCandidateMatrix(bkd, basis, candidate_samples, weighting)
        self._precond_mat = self._matrix.matrix()

        # Initialize QR factorizer
        self._factorizer = PivotedQRFactorizer(bkd)
        self._selected_indices: Optional[Array] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def ncandidates(self) -> int:
        """Return total number of candidate samples."""
        return self._candidates.shape[1]

    def sample(self, nsamples: int) -> Array:
        """Select Fekete points from candidates.

        Parameters
        ----------
        nsamples : int
            Number of points to select.

        Returns
        -------
        Array
            Selected samples. Shape: (nvars, nsamples)
        """
        if nsamples > self.ncandidates():
            raise ValueError(
                f"Cannot select {nsamples} samples from {self.ncandidates()} candidates"
            )

        # Use QR with column pivoting on transposed preconditioned matrix
        self._selected_indices = self._factorizer.select_points(
            self._precond_mat, nsamples
        )
        return self._candidates[:, self._selected_indices]

    def get_selected_indices(self) -> Array:
        """Return indices of selected samples from candidate set."""
        if self._selected_indices is None:
            raise RuntimeError("Must call sample() first")
        return self._selected_indices

    def __repr__(self) -> str:
        n_selected = (
            len(self._selected_indices) if self._selected_indices is not None else 0
        )
        return (
            f"FeketeSampler(ncandidates={self.ncandidates()}, nselected={n_selected})"
        )


class WeightedLejaSampler(LejaSampler[Array]):
    """:class:`LejaSampler` under its earlier name and signature.

    Kept for existing callers: ``initial_weighting`` is ``weighting``, and
    ``update_weights`` (now on :class:`LejaSampler`) keeps the selected
    points and rescales the factorization.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        basis: LejaBasisProtocol[Array],
        candidate_samples: Array,
        initial_weighting: Optional[LejaWeightingProtocol[Array]] = None,
        atol: float = 0.0,
        rtol: float = 1e-14,
        factorizer: LejaFactorizerFactoryProtocol[Array] = PivotedLUFactorizer,
    ):
        super().__init__(
            bkd, basis, candidate_samples, initial_weighting, atol, rtol, factorizer
        )

    def __repr__(self) -> str:
        return (
            f"WeightedLejaSampler(ncandidates={self.ncandidates()}, "
            f"nselected={self.nsamples()})"
        )
