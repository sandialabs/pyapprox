r"""Proper orthogonal decomposition of a snapshot matrix.

The same eigenpairs serve as a random-field expansion and as a
reduction: the leading eigenvectors of the sample covariance of the
snapshots, orthonormal in a metric, truncated by count or by energy.
:func:`fit_snapshot_basis` computes them once, and each reading builds
on its result.

Given snapshots :math:`A`, shape ``(nstates, nsamples)``, optionally
centered, the decomposition is

.. math:: A = U S V^T, \qquad C = \frac{A A^T}{n - 1} = U \frac{S^2}{n - 1} U^T,

so the sample-covariance eigenvalues are :math:`s_i^2/(n-1)` and the
basis is :math:`U`, orthonormal in the metric. The ``(n - 1)`` is
Bessel's correction, making the eigenvalues those of the unbiased
sample covariance rather than of :math:`A A^T` itself.
"""

from dataclasses import dataclass
from typing import Generic, Optional

from pyapprox.linalg.inner_product import InnerProductProtocol
from pyapprox.linalg.lowrank.snapshot_eigensolvers import (
    SnapshotEigenSolverProtocol,
    default_snapshot_eigensolver,
)
from pyapprox.linalg.lowrank.truncation import resolve_nterms
from pyapprox.util.backends.protocols import Array, Backend


@dataclass(frozen=True)
class SnapshotBasis(Generic[Array]):
    r"""A truncated, metric-orthonormal basis fitted to snapshots.

    Attributes
    ----------
    mean : Array
        Shape ``(nstates,)``. The field subtracted before decomposing:
        the sample mean, the field given as ``center_by``, or zeros when
        the snapshots were decomposed as given.
    basis : Array
        Shape ``(nstates, nterms)``. The unweighted eigenvectors,
        orthonormal in the metric the fit was given, with the sign
        convention of
        :func:`~pyapprox.linalg.lowrank.eigenpairs.finalize_eigenpairs`.
    singular_values : Array
        Shape ``(nterms,)``. The raw :math:`s_i` of the (centered)
        snapshot matrix in the metric, descending.
    standard_deviations : Array
        Shape ``(nterms,)``. :math:`s_i / \sqrt{n - 1}`, the standard
        deviation of the snapshots' coordinate along each mode.
    eigenvalues : Array
        Shape ``(nterms,)``. :math:`s_i^2 / (n - 1)`, the sample
        covariance eigenvalues: how much variance each mode carries.
    """

    mean: Array
    basis: Array
    singular_values: Array
    standard_deviations: Array
    eigenvalues: Array

    def nterms(self) -> int:
        """Number of retained modes."""
        return int(self.eigenvalues.shape[0])

    def nstates(self) -> int:
        """Dimension of the space the basis lives in."""
        return int(self.basis.shape[0])


def fit_snapshot_basis(
    snapshots: Array,
    bkd: Backend[Array],
    *,
    nterms: Optional[int] = None,
    variance_fraction: Optional[float] = None,
    center: bool = True,
    center_by: Optional[Array] = None,
    metric: Optional[InnerProductProtocol[Array]] = None,
    eigensolver: Optional[SnapshotEigenSolverProtocol[Array]] = None,
) -> SnapshotBasis[Array]:
    r"""Fit a POD basis to snapshots, truncated by count or by energy.

    The snapshots are decomposed directly rather than through a formed
    sample covariance, which would square the condition number. How the
    decomposition is done is the injected eigensolver's business; what
    stays here is the sample-covariance scaling, which needs to know the
    columns are samples.

    Parameters
    ----------
    snapshots : Array
        Shape ``(nstates, nsamples)``, one snapshot per column.
    bkd : Backend[Array]
        Computational backend.
    nterms : int, optional
        Number of modes to keep. Cannot be combined with
        ``variance_fraction``; when neither is given, every mode carrying
        variance is kept.
    variance_fraction : float, optional
        Keep the fewest modes carrying this fraction of the total
        variance. Requires an exact ``eigensolver``, since it is a
        question about the discarded modes as well as the kept ones.
    center : bool
        Subtract the sample mean before decomposing, and report it as
        :attr:`SnapshotBasis.mean`. False decomposes the snapshots as
        given (uncentered POD) and reports a zero mean.
    center_by : Array, optional
        Shape ``(nstates,)`` or ``(nstates, 1)``. Subtract this field
        rather than the sample mean, and report it as the mean. For
        snapshots drawn to cover a parameter space, whose sample mean is
        an artifact of the design. Cannot be combined with
        ``center=True``.
    metric : InnerProductProtocol, optional
        The inner product the basis is orthonormal in. None means
        Euclidean, which biases the basis toward wherever a non-uniform
        mesh is refined.
    eigensolver : SnapshotEigenSolverProtocol, optional
        How the basis is extracted. Defaults to the solver matching the
        metric -- the SVD when it is diagonal, the method of snapshots
        otherwise. An approximate solver never forms the whole spectrum,
        so it needs ``nterms``.

    Returns
    -------
    SnapshotBasis[Array]
        The mean, the truncated basis and its spectrum.

    Raises
    ------
    ValueError
        If ``center`` and ``center_by`` are both given, if ``nterms``
        and ``variance_fraction`` are both given, or if the eigensolver
        or truncation rule rejects the request.
    """
    if center and center_by is not None:
        raise ValueError(
            "pass either center=True or center_by, not both: "
            "center takes the sample mean while center_by takes the "
            "field given, and together they leave it undefined which "
            "is subtracted"
        )
    if nterms is not None and variance_fraction is not None:
        raise ValueError(
            "pass either nterms or variance_fraction, not both: they "
            "are two answers to one question and giving both leaves "
            "it undefined which truncates"
        )
    if center:
        mean = bkd.mean(snapshots, axis=1)
        snapshots = snapshots - mean[:, None]
    elif center_by is not None:
        mean = bkd.reshape(center_by, (int(center_by.shape[0]),))
        snapshots = snapshots - mean[:, None]
    else:
        mean = bkd.zeros_like(snapshots[:, 0])
    solver = (
        default_snapshot_eigensolver(bkd, metric)
        if eigensolver is None
        else eigensolver
    )
    # Ask for the count when one was given. A variance fraction cannot
    # be answered without the whole spectrum, so that case requests
    # everything and slices afterwards.
    #
    # The count is not merely a hint. An approximate solver never forms
    # the whole spectrum and so cannot supply the numerical rank;
    # passing None makes it unusable here rather than merely unhelped.
    decomposition = solver.solve(
        snapshots,
        None if variance_fraction is not None else nterms,
        metric,
    )
    eig_vals = decomposition.eigenvalues
    eig_vecs = decomposition.eigenvectors
    if nterms is None and variance_fraction is None:
        nkept = int(eig_vals.shape[0])
    else:
        nkept = resolve_nterms(
            eig_vals,
            bkd,
            nterms=nterms,
            variance_fraction=variance_fraction,
        )
    eig_vals = eig_vals[:nkept]
    eig_vecs = eig_vecs[:, :nkept]

    # Solvers return eigenvalues of A A^T, so the singular values are
    # their square roots. Clipped to zero inside finalize_eigenpairs, so
    # the sqrt cannot produce NaN.
    singular_values = bkd.sqrt(eig_vals)
    # The only place the 1/(n - 1) of the sample covariance is applied.
    nsamples = snapshots.shape[1]
    standard_deviations = singular_values / bkd.sqrt(bkd.full((1,), nsamples - 1)[0])
    # Every consumer applies this scaling one entry per mode, and the
    # failure if it is not would be silent: a length-one vector
    # broadcasts across every mode with one scale applied uniformly.
    if standard_deviations.ndim != 1 or int(standard_deviations.shape[0]) != nkept:
        raise ValueError(
            f"standard_deviations must be 1D with one entry per mode "
            f"({nkept}), got shape {tuple(standard_deviations.shape)}"
        )
    return SnapshotBasis(
        mean=mean,
        basis=eig_vecs,
        singular_values=singular_values,
        standard_deviations=standard_deviations,
        eigenvalues=standard_deviations**2,
    )
