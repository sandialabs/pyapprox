"""The weighted points-by-basis system that Leja selection and least
orthogonal interpolation factor, as an immutable value.

Rows are points, columns basis functions, each row scaled by the square
root of the point's weight. :class:`PivotedInterpolationSystem` owns that
matrix, its :class:`~pyapprox.linalg.pivoted_lu.BlockPivotedLU`, the
column blocking and the weighting, and is the one place where weights
are computed and interpolants solved. Leja selection and least orthogonal
interpolation differ only by the injected pivot rule and blocking; static
and adaptive use differ only by how often the system is grown.

Every change returns a new system sharing the arrays it does not change,
so an adaptive driver can try several growths of one system and keep
one: nothing the caller holds is modified.
"""

import copy
from typing import (
    Generic,
    List,
    Optional,
    Protocol,
    Self,
    Sequence,
    Tuple,
    runtime_checkable,
)

from pyapprox.linalg.pivoted_lu import BlockPivotedLU, BlockPivotRuleProtocol
from pyapprox.util.backends.protocols import Array, Backend

from .protocols import LejaBasisProtocol, LejaWeightingProtocol


@runtime_checkable
class ColumnBlockingProtocol(Protocol):
    """Splits the basis columns into blocks factored one at a time."""

    def widths(self, nterms: int) -> List[int]:
        """Return the block widths in column order, summing to ``nterms``."""
        ...


class SingleColumnBlocking:
    """Every column its own block: with a rank-revealing rule, Leja."""

    def widths(self, nterms: int) -> List[int]:
        """Return ``nterms`` ones."""
        return [1] * nterms

    def __repr__(self) -> str:
        return "SingleColumnBlocking()"


class FixedBlocking:
    """Given block widths, e.g. ``[1, 2, 2, ...]`` for a one-variable
    trigonometric basis graded by frequency.

    Parameters
    ----------
    widths : Sequence[int]
        Positive block widths in column order.
    """

    def __init__(self, widths: Sequence[int]) -> None:
        self._widths = [int(w) for w in widths]
        if not self._widths or any(w <= 0 for w in self._widths):
            raise ValueError(f"widths must be positive, got {self._widths}")

    def widths(self, nterms: int) -> List[int]:
        """Return the widths.

        Raises
        ------
        ValueError
            If they do not sum to ``nterms``.
        """
        if sum(self._widths) != nterms:
            raise ValueError(
                f"widths {self._widths} sum to {sum(self._widths)}, not {nterms}"
            )
        return list(self._widths)

    def __repr__(self) -> str:
        return f"FixedBlocking({self._widths})"


@runtime_checkable
class GradedIndexBasisProtocol(Protocol, Generic[Array]):
    """A basis whose columns are labeled by multi-indices."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def get_indices(self) -> Array:
        """Return the multi-indices of the columns. Shape: (nvars, nterms)"""
        ...


class TotalDegreeBlocking(Generic[Array]):
    """One block per total degree of a basis's multi-indices.

    Parameters
    ----------
    basis : GradedIndexBasisProtocol[Array]
        Its columns must be in nondecreasing total degree.

    Raises
    ------
    TypeError
        If ``basis`` does not satisfy :class:`GradedIndexBasisProtocol`.
    ValueError
        If the columns are not in nondecreasing total degree.
    """

    def __init__(self, basis: GradedIndexBasisProtocol[Array]) -> None:
        if not isinstance(basis, GradedIndexBasisProtocol):
            raise TypeError(
                "basis must satisfy GradedIndexBasisProtocol, got "
                f"{type(basis).__name__}"
            )
        bkd = basis.bkd()
        totals = bkd.sum(basis.get_indices(), axis=0)
        degrees = [bkd.to_int(totals[ii]) for ii in range(int(totals.shape[0]))]
        if any(later < earlier for earlier, later in zip(degrees, degrees[1:])):
            raise ValueError(
                f"columns must be in nondecreasing total degree, got {degrees}"
            )
        self._widths: List[int] = []
        for ii, degree in enumerate(degrees):
            if ii > 0 and degree == degrees[ii - 1]:
                self._widths[-1] += 1
            else:
                self._widths.append(1)

    def widths(self, nterms: int) -> List[int]:
        """Return the number of columns of each total degree.

        Raises
        ------
        ValueError
            If the basis does not have ``nterms`` columns.
        """
        if sum(self._widths) != nterms:
            raise ValueError(f"the basis has {sum(self._widths)} columns, not {nterms}")
        return list(self._widths)

    def __repr__(self) -> str:
        return f"TotalDegreeBlocking({self._widths})"


class PivotedInterpolationSystem(Generic[Array]):
    """``diag(sqrt(w)) @ basis(samples)`` and its block-pivoted LU.

    Pivots are interpolation points; :meth:`coefficients` solves for the
    interpolant at them. Points enter as candidates a later
    :meth:`selected` may choose (Leja selection) or as nodes that must be
    pivots (interpolating given points). Weights are recomputed on every
    row whenever rows or columns change (the inverse Christoffel function
    depends on both) and applied by rescaling the factors, never by
    refactoring.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    basis : LejaBasisProtocol[Array]
        ``basis(samples)`` has shape (nsamples, nterms).
    samples : Array
        The first points, all candidates. Shape: (nvars, nsamples)
    weighting : LejaWeightingProtocol[Array], optional
        ``weighting(samples, basis_values)`` -> positive weights
        (nsamples, 1); None for unit weights.
    pivot_rule : BlockPivotRuleProtocol[Array], optional
        Passed to :class:`~pyapprox.linalg.pivoted_lu.BlockPivotedLU`;
        partial pivoting by default.
    blocking : ColumnBlockingProtocol, optional
        Column blocks of ``basis``; None factors without blocks (a rule
        returning a rotation needs them).
    atol, rtol : float
        The factorization's stopping test.
    init_pivots : Array, optional
        Rows of ``samples`` to pivot on first, in order.

    Raises
    ------
    ValueError
        If ``samples`` is not 2D, or the weights are not positive.
    TypeError
        If ``basis`` is not callable or ``blocking`` does not satisfy
        :class:`ColumnBlockingProtocol`.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        basis: LejaBasisProtocol[Array],
        samples: Array,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        pivot_rule: Optional[BlockPivotRuleProtocol[Array]] = None,
        blocking: Optional[ColumnBlockingProtocol] = None,
        atol: float = 0.0,
        rtol: float = 1e-14,
        init_pivots: Optional[Array] = None,
    ) -> None:
        if not callable(basis):
            raise TypeError(f"basis must be callable, got {type(basis).__name__}")
        if blocking is not None and not isinstance(blocking, ColumnBlockingProtocol):
            raise TypeError(
                "blocking must satisfy ColumnBlockingProtocol, got "
                f"{type(blocking).__name__}"
            )
        if samples.ndim != 2:
            raise ValueError(f"samples must be 2D, got shape {tuple(samples.shape)}")
        self._bkd = bkd
        self._basis = basis
        self._weighting = weighting
        self._samples = samples
        self._basis_mat = basis(samples)
        self._sqrt_w = self._sqrt_weights(samples, self._basis_mat, weighting)
        widths = None
        if blocking is not None:
            widths = blocking.widths(int(self._basis_mat.shape[1]))
        self._lu = BlockPivotedLU(
            bkd,
            self._sqrt_w[:, None] * self._basis_mat,
            atol=atol,
            rtol=rtol,
            init_pivots=init_pivots,
            pivot_rule=pivot_rule,
            block_widths=widths,
        )

    def _sqrt_weights(
        self,
        samples: Array,
        basis_mat: Array,
        weighting: Optional[LejaWeightingProtocol[Array]],
    ) -> Array:
        bkd = self._bkd
        if weighting is None:
            return bkd.ones((int(basis_mat.shape[0]),), dtype=basis_mat.dtype)
        weights = weighting(samples, basis_mat)
        weights = weights[:, 0] if weights.ndim == 2 else weights
        if bkd.to_float(bkd.min(weights)) <= 0.0:
            raise ValueError("weights must be positive")
        return bkd.sqrt(weights)

    def _evolved(self) -> Self:
        """A copy whose factorization can change without changing this."""
        twin = copy.copy(self)
        twin._lu = self._lu.copy()
        return twin

    def _reweighted(self, samples: Array, basis_mat: Array) -> Array:
        """Recompute the weights on ``samples`` (all rows, the current
        ones first), rescale the current rows' factors to them, and return
        the new square-root weights."""
        sqrt_w = self._sqrt_weights(samples, basis_mat, self._weighting)
        nold = int(self._sqrt_w.shape[0])
        self._lu.rescale_rows(sqrt_w[:nold] / self._sqrt_w)
        return sqrt_w

    # ---- queries -------------------------------------------------------
    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def samples(self) -> Array:
        """Return every point, candidates and pivots. Shape: (nvars, nsamples)"""
        return self._samples

    def nsamples(self) -> int:
        """Return the number of points."""
        return int(self._samples.shape[1])

    def nterms(self) -> int:
        """Return the number of basis functions."""
        return int(self._basis_mat.shape[1])

    def basis_matrix(self) -> Array:
        """Return the unweighted basis at every point. Shape: (nsamples, nterms)"""
        return self._basis_mat

    def sqrt_weights(self) -> Array:
        """Return the square roots of the row weights. Shape: (nsamples,)"""
        return self._sqrt_w

    def npivots(self) -> int:
        """Return the number of interpolation points (pivots)."""
        return self._lu.npivots()

    def pivots(self) -> Array:
        """Return the rows that are interpolation points, in pivot order."""
        return self._lu.pivots()

    def pivot_samples(self) -> Array:
        """Return the interpolation points. Shape: (nvars, npivots)"""
        return self._samples[:, self._lu.pivots()]

    def success(self) -> bool:
        """Return True if the last change reached the pivots asked for."""
        return self._lu.success()

    def termination_message(self) -> str:
        """Return the factorization's termination message."""
        return self._lu.termination_message()

    def coefficients(self, values: Array) -> Array:
        r"""Return the interpolant's coefficients on all basis functions.

        With the weights :math:`D`, the factors satisfy :math:`(D V)_p H^T
        = L U` on the pivot rows :math:`p`, so :math:`c = H^T u` with
        :math:`L U u = (D f)_p` interpolates :math:`f` there. Columns the
        factorization has not consumed get zero.

        Parameters
        ----------
        values : Array
            Values at every point. Shape: (nqoi, nsamples)

        Returns
        -------
        Array
            Shape: (nterms, nqoi)

        Raises
        ------
        ValueError
            If ``values`` does not have shape (nqoi, nsamples).
        """
        bkd = self._bkd
        if values.ndim != 2 or int(values.shape[1]) != self.nsamples():
            raise ValueError(
                f"values must have shape (nqoi, {self.nsamples()}), got "
                f"{tuple(values.shape)}"
            )
        nqoi = int(values.shape[0])
        if self.npivots() == 0:
            return bkd.zeros((self.nterms(), nqoi), dtype=values.dtype)
        lower, upper = self._lu.factors()
        pivots = self._lu.pivots()
        rhs = self._sqrt_w[pivots][:, None] * values.T[pivots]
        coef = bkd.solve_triangular(lower, rhs, lower=True, unit_diagonal=True)
        coef = bkd.solve_triangular(upper, coef, lower=False)
        coef = self._lu.rotation().T @ coef
        rest = self.nterms() - int(coef.shape[0])
        return bkd.concatenate(
            [coef, bkd.zeros((rest, nqoi), dtype=coef.dtype)], axis=0
        )

    def quadrature_weights(self, moments: Array) -> Array:
        r"""Return the interpolatory quadrature weights at the pivots.

        With :math:`m_j` the integral of basis function :math:`j` against a
        measure, the integral of the interpolant is :math:`m^T c =
        m^T H^T U^{-1} L^{-1} (D f)_p` (see :meth:`coefficients`), so the
        weights at the pivots are :math:`w_p = D_p L^{-T} U^{-T} H m`: two
        triangular solves. The rule integrates the interpolant exactly, so
        it is exact on the space it interpolates in (for least orthogonal
        interpolation, the space of the consumed column blocks); weights
        may be negative. Moments of columns not consumed do not enter.
        For a basis orthonormal under a probability measure whose first
        function is constant, the moments are :math:`e_0`.

        Parameters
        ----------
        moments : Array
            Integrals of the basis functions, one column per measure.
            Shape: (nterms, nmeasures)

        Returns
        -------
        Array
            Weights at :meth:`pivot_samples`, in pivot order.
            Shape: (npivots, nmeasures)

        Raises
        ------
        ValueError
            If ``moments`` does not have shape (nterms, nmeasures), or the
            system has no pivots.
        """
        bkd = self._bkd
        if moments.ndim != 2 or int(moments.shape[0]) != self.nterms():
            raise ValueError(
                f"moments must have shape ({self.nterms()}, nmeasures), got "
                f"{tuple(moments.shape)}"
            )
        if self.npivots() == 0:
            raise ValueError("the system has no pivots; call selected first")
        lower, upper = self._lu.factors()
        hmat = self._lu.rotation()
        weights = hmat @ moments[: int(hmat.shape[1])]
        weights = bkd.solve_triangular(upper.T, weights, lower=True)
        weights = bkd.solve_triangular(
            lower.T, weights, lower=False, unit_diagonal=True
        )
        return self._sqrt_w[self._lu.pivots()][:, None] * weights

    # ---- changes, each returning a new system --------------------------
    def selected(self, npivots: int) -> Self:
        """Return the system with up to ``npivots`` pivots chosen from the
        candidates by the pivot rule; :meth:`success` says whether all
        were found."""
        twin = self._evolved()
        twin._lu.update(npivots)
        return twin

    def with_candidates(self, samples: Array) -> Self:
        """Return the system with ``samples`` (nvars, nnew) added as
        candidates; the pivots are unchanged."""
        twin, rows = self._with_rows(samples)
        twin._lu.add_rows(rows)
        return twin

    def with_nodes(self, samples: Array) -> Self:
        """Return the system with ``samples`` (nvars, nnew) added as pivots,
        one at a time, each in the first column block where it does not
        vanish (least orthogonal interpolation's node addition).

        Raises
        ------
        ValueError
            Unless every current point is a pivot and the pivot rule
            returns rotations on column blocks.
        """
        twin, rows = self._with_rows(samples)
        twin._lu.insert_pivot_rows(rows)
        return twin

    def _with_rows(self, samples: Array) -> Tuple[Self, Array]:
        """A copy with ``samples`` appended to the points and the weights
        recomputed on all of them, and the new weighted rows."""
        bkd = self._bkd
        if samples.ndim != 2 or int(samples.shape[0]) != int(self._samples.shape[0]):
            raise ValueError(
                f"samples must have shape ({int(self._samples.shape[0])}, nnew), "
                f"got {tuple(samples.shape)}"
            )
        twin = self._evolved()
        new_mat = self._basis(samples)
        twin._samples = bkd.concatenate([self._samples, samples], axis=1)
        twin._basis_mat = bkd.concatenate([self._basis_mat, new_mat], axis=0)
        twin._sqrt_w = twin._reweighted(twin._samples, twin._basis_mat)
        nold = self.nsamples()
        return twin, twin._sqrt_w[nold:, None] * new_mat

    def with_basis(self, basis: LejaBasisProtocol[Array], rtol: float = 1e-12) -> Self:
        """Return the system on a larger basis whose leading functions are
        the current ones; the new functions are one new column block.

        Raises
        ------
        ValueError
            If ``basis`` has fewer functions, or its leading functions
            differ from the current ones at the points by more than
            ``rtol`` relative to their size.
        """
        bkd = self._bkd
        new_mat = basis(self._samples)
        nold = self.nterms()
        if int(new_mat.shape[1]) < nold:
            raise ValueError(
                f"the new basis has {int(new_mat.shape[1])} functions, "
                f"fewer than {nold}"
            )
        diff = bkd.to_float(bkd.max(bkd.abs(new_mat[:, :nold] - self._basis_mat)))
        size = bkd.to_float(bkd.max(bkd.abs(self._basis_mat)))
        if diff > rtol * max(size, 1.0):
            raise ValueError(
                "the new basis must extend the current one: its leading "
                f"{nold} functions differ at the points by {diff:.1e}"
            )
        twin = self._evolved()
        twin._basis, twin._basis_mat = basis, new_mat
        twin._sqrt_w = twin._reweighted(self._samples, new_mat)
        if int(new_mat.shape[1]) > nold:
            twin._lu.add_columns(twin._sqrt_w[:, None] * new_mat[:, nold:])
        return twin

    def with_weighting(self, weighting: Optional[LejaWeightingProtocol[Array]]) -> Self:
        """Return the system with ``weighting`` in place of the current
        one; the pivots are unchanged, later ones see the new weights."""
        twin = self._evolved()
        twin._weighting = weighting
        twin._sqrt_w = twin._reweighted(self._samples, self._basis_mat)
        return twin

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(nsamples={self.nsamples()}, "
            f"nterms={self.nterms()}, npivots={self.npivots()}, "
            f"weighting={type(self._weighting).__name__})"
        )
