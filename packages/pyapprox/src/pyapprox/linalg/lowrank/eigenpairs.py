"""The convention every eigensolver returns its eigenpairs in.

Raw eigenpairs of a symmetrized operator come back weighted, unsorted,
with arbitrary signs and possibly with small negative eigenvalues. The
functions here undo the weighting, clip, sort with deterministic
tie-breaking, reject terms that carry no variance and fix the signs, so
that every solver -- kernel or snapshot, dense or matrix-free -- hands
its caller the same thing.
"""

from typing import Optional, Tuple

import numpy as np

from pyapprox.linalg.eigenvector_signs import eigenvector_signs
from pyapprox.linalg.lowrank.truncation import by_numerical_rank
from pyapprox.util.backends.protocols import Array, Backend


def sort_eigenpairs(
    eig_vals: Array,
    eig_vecs: Array,
    nterms: int,
    bkd: Backend[Array],
) -> Tuple[Array, Array, Array]:
    """Sort eigenpairs by descending eigenvalue with tie-breaking.

    For eigenvalues that are equal up to 12 decimal places, breaks ties
    using the magnitude of the first entry in the eigenvector. This ensures
    cross-platform consistency.

    Parameters
    ----------
    eig_vals : Array, shape (nterms,)
        Eigenvalues.
    eig_vecs : Array, shape (ncoords, nterms)
        Eigenvectors as columns.
    nterms : int
        Number of terms to keep.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    sorted_eig_vals : Array, shape (nterms,)
        Sorted eigenvalues (descending).
    sorted_eig_vecs : Array, shape (ncoords, nterms)
        Correspondingly sorted eigenvectors.
    order : Array, shape (nterms,)
        The column each sorted position came from, so that a caller
        holding a second factor of the same decomposition can apply the
        identical permutation. Returned for the reason
        :func:`~pyapprox.linalg.eigenvector_signs.eigenvector_signs`
        returns its signs: the alternative is
        a caller re-deriving the rule above, and a tie broken
        differently in two places leaves a pair of factors that no
        longer reconstructs the matrix -- with the right shape, and no
        error.
    """
    # Sort by eigenvalue descending, then by magnitude of first
    # eigenvector entry (for tie-breaking across platforms)
    rounded_vals = bkd.asarray(np.round(bkd.to_numpy(eig_vals), decimals=12))
    sorted_tuples = sorted(
        zip(
            bkd.arange(nterms, dtype=int),
            rounded_vals,
            -bkd.abs(eig_vecs[0, :]),
        ),
        key=lambda tup: (tup[1], tup[2]),
        reverse=True,
    )
    II = bkd.hstack([tup[0] for tup in sorted_tuples])
    return eig_vals[II], eig_vecs[:, II], II


def finalize_eigenpairs(
    eig_vals: Array,
    eig_vecs: Array,
    sqrt_weights: Optional[Array],
    nterms: int,
    bkd: Backend[Array],
) -> Tuple[Array, Array]:
    r"""Put raw eigenpairs into the convention every caller expects.

    Given eigenpairs of the symmetrized operator
    :math:`W^{1/2} K W^{1/2}`, undo the weighting, clip negative
    eigenvalues to zero, sort descending and fix signs.

    Public and free-standing rather than a method on a base class,
    because two callers need it without fitting the base class's
    ``solve`` skeleton: a Nystrom expansion produces an extension matrix
    alongside its eigenpairs, and an external solver satisfying the
    protocol directly should not have to reimplement the convention or
    reach into a private base.

    Every step here fails *silently* when skipped. Omit the
    un-weighting and the eigenvectors come back in the symmetrized
    convention; omit the sort and "leading" terms are not the leading
    ones; omit the sign fix and results differ between platforms. None
    of those raises, and all produce output of the right shape. That is
    why the step is centralized rather than left to each solver.

    The clip needs its own explanation, since zero is not an arbitrary
    floor, and it is paired with a check that separates the two cases
    it would otherwise conflate.

    A covariance operator is positive semi-definite, so its eigenvalues
    are non-negative in exact arithmetic. Finite precision returns small
    negatives for those that should be zero -- measured between -2e-16
    and -8e-16 relative to the largest eigenvalue, across several
    problem sizes and correlation lengths, so within a small factor of
    machine epsilon. A KLE takes ``sqrt`` of each eigenvalue to scale
    its basis, so an unclipped negative becomes NaN and propagates into
    every field evaluation. Clipping *that* is correct.

    What the clip must not absorb is over-requesting. Asking for more
    terms than the operator's numerical rank yields a tail of near-zero
    eigenvalues, and clipping alone would turn them into modes that
    exist in shape but carry no variance -- zero columns in the basis,
    silently. So the clip runs first, to keep genuine rounding from
    becoming NaN, and :func:`_reject_negligible_terms` then rejects
    what survives truncation still negligible.

    Parameters
    ----------
    eig_vals : Array
        Eigenvalues of the symmetrized operator.
    eig_vecs : Array
        Corresponding eigenvectors, shape ``(N, k)``.
    sqrt_weights : Array, optional
        Square roots of the quadrature weights, shape ``(N,)``. When
        None the eigenvectors are already in the unweighted convention.
    nterms : int
        Number of eigenpairs to keep.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    eig_vals : Array
        Shape ``(nterms,)``, descending, non-negative.
    eig_vecs : Array
        Shape ``(N, nterms)``, unweighted convention, deterministic sign.
    """
    vals, vecs, _, _ = finalize_eigenpairs_with_convention(
        eig_vals, eig_vecs, sqrt_weights, nterms, bkd
    )
    return vals, vecs


def finalize_eigenpairs_with_convention(
    eig_vals: Array,
    eig_vecs: Array,
    sqrt_weights: Optional[Array],
    nterms: int,
    bkd: Backend[Array],
) -> Tuple[Array, Array, Array, Array]:
    """:func:`finalize_eigenpairs`, also reporting what it applied.

    The convention reorders and flips columns, and a caller holding the
    other factor of the same decomposition must apply the identical
    permutation and signs or the pair stops reconstructing the matrix.
    Reporting them is what lets that caller follow along instead of
    re-deriving the rules -- which would put the tie-breaking logic in
    two places, free to disagree, and a disagreement here is silent
    because the mismatched pair still has the right shape.

    Returns
    -------
    eig_vals : Array
        Shape ``(nterms,)``, descending, non-negative.
    eig_vecs : Array
        Shape ``(N, nterms)``, unweighted convention, deterministic sign.
    order : Array
        Shape ``(nterms,)``. The pre-sort column each kept position came
        from.
    signs : Array
        Shape ``(nterms,)``. The flip applied to each column *after* the
        reordering, so the two compose in that order.
    """
    if sqrt_weights is not None:
        eig_vecs = eig_vecs / sqrt_weights[:, None]
    eig_vals = bkd.maximum(eig_vals, bkd.asarray([0.0]))
    eig_vals, eig_vecs, order = sort_eigenpairs(eig_vals, eig_vecs, nterms, bkd)
    _reject_negligible_terms(eig_vals, bkd)
    eig_vecs, signs = eigenvector_signs(eig_vecs, bkd)
    return eig_vals, eig_vecs, order, signs


def usable_nterms(eig_vals: Array, bkd: Backend[Array]) -> int:
    """How many of ``eig_vals`` carry variance rather than rounding.

    Shares its threshold with :func:`_reject_negligible_terms`, so a
    basis truncated to this many terms is exactly one that passes that
    check. Kept as a name here because callers reach for it through the
    eigensolvers; the policy itself is
    :func:`~pyapprox.linalg.lowrank.truncation.by_numerical_rank`,
    alongside the other truncation rules.
    """
    return by_numerical_rank(eig_vals, bkd)


def _reject_negligible_terms(eig_vals: Array, bkd: Backend[Array]) -> None:
    """Refuse a basis containing modes that carry no variance.

    A KLE scales each eigenvector by ``sqrt(eigenvalue)``, so a term
    whose eigenvalue is zero to machine precision contributes a column
    of zeros: a mode the caller asked for and did not get. It arises
    from requesting more terms than the operator supplies, which is
    easy to do because smooth kernels are severely rank deficient --
    a squared exponential on 100 points has numerical rank 15 at
    lengthscale 0.3, so anything past the fifteenth term is empty.

    Note this is a check on the *retained* terms, not on the operator.
    Rank deficiency itself is normal and not an error; the covariance
    is positive semi-definite rather than positive definite, and the
    zeros further down its spectrum are simply not requested. Only a
    zero that survives truncation means the caller was handed a mode
    that does not exist.

    Eigenvalues negative by more than rounding are caught here too,
    under the same message: both mean the requested terms outran what
    the operator can supply. Genuine rounding on a true zero was
    measured between -2e-16 and -8e-16 relative across problem sizes
    200 to 900, within a small factor of machine epsilon, so the
    ``n * eps`` threshold sits four orders above it.
    """
    largest = bkd.to_float(bkd.max(eig_vals))
    if largest <= 0.0:
        # Nothing positive to scale the tolerance against, and the
        # cause differs by sign: all-zero means the operator has no
        # modes at these points, while a negative maximum means it is
        # indefinite and so is not a covariance at all.
        raise ValueError(
            f"the largest retained eigenvalue is {largest:.3e}, so the "
            "operator supplies no usable modes at these points"
            + (
                "; a negative maximum means it is indefinite rather than "
                "merely rank deficient"
                if largest < 0.0
                else ""
            )
        )
    nvals = int(eig_vals.shape[0])
    tolerance = largest * nvals * bkd.eps()
    negligible = int((bkd.to_numpy(eig_vals) <= tolerance).sum())
    if negligible > 0:
        raise ValueError(
            f"{negligible} of the {nvals} requested KLE terms have "
            f"eigenvalues at or below {tolerance:.3e}, which is rounding "
            "error rather than variance. Those terms would contribute "
            "columns of zeros to the basis. Request at most "
            f"{nvals - negligible} terms, or use a kernel whose spectrum "
            "decays more slowly."
        )
