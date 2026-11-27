r"""A Karhunen-Loeve expansion estimated from field samples.

The sample covariance of the realizations stands in for the covariance
operator. Its eigenpairs are those of the snapshot decomposition
:func:`~pyapprox.linalg.lowrank.pod.fit_snapshot_basis` computes; what
this module adds is reading them as an expansion,

.. math:: f = \bar{f} + \sigma \sum_i \sqrt{\lambda_i}\, \phi_i z_i,
          \qquad \lambda_i = \frac{s_i^2}{n - 1},

with :math:`s_i` the singular values of the (centered) samples in the
metric and :math:`n` the number of samples. The result is an ordinary
:class:`~pyapprox.randomfields.precomputed_kle.PrecomputedKLE`: once the
basis is estimated, evaluating it needs nothing about where it came
from.
"""

from typing import Optional

from pyapprox.linalg.inner_product import InnerProductProtocol
from pyapprox.linalg.lowrank.pod import fit_snapshot_basis
from pyapprox.linalg.lowrank.snapshot_eigensolvers import (
    SnapshotEigenSolverProtocol,
)
from pyapprox.randomfields.precomputed_kle import PrecomputedKLE
from pyapprox.util.backends.protocols import Array, Backend


def empirical_kle(
    samples: Array,
    bkd: Backend[Array],
    *,
    nterms: Optional[int] = None,
    variance_fraction: Optional[float] = None,
    center: bool = True,
    metric: Optional[InnerProductProtocol[Array]] = None,
    eigensolver: Optional[SnapshotEigenSolverProtocol[Array]] = None,
    sigma: float = 1.0,
    use_log: bool = False,
) -> PrecomputedKLE[Array]:
    r"""Estimate a KLE from realizations of a field.

    Parameters
    ----------
    samples : Array
        Shape ``(ncoords, nsamples)``, one realization per column.
    bkd : Backend[Array]
        Computational backend.
    nterms : int, optional
        Number of terms. Cannot be combined with ``variance_fraction``;
        when neither is given, every mode carrying variance is kept.
    variance_fraction : float, optional
        Keep the fewest modes carrying this fraction of the total
        variance. Requires an exact ``eigensolver``.
    center : bool
        Subtract the sample mean before decomposing and use it as the
        mean field, so the eigenvalues are those of the sample
        covariance. False decomposes the samples as given (the second
        moment about zero) and takes a zero mean field.
    metric : InnerProductProtocol, optional
        The inner product the eigenvectors are orthonormal in, e.g.
        ``DiagonalInnerProduct(quad_weights, bkd)`` for quadrature
        weights or a FEM mass matrix. None means Euclidean.
    eigensolver : SnapshotEigenSolverProtocol, optional
        How the basis is extracted. Defaults to the solver matching the
        metric.
    sigma : float
        Standard deviation scaling applied to the expansion.
    use_log : bool
        When True the expansion is exponentiated, giving a lognormal
        field.

    Returns
    -------
    PrecomputedKLE[Array]
        The estimated expansion, with eigenvalues
        :math:`s_i^2 / (n - 1)`.

    Raises
    ------
    ValueError
        If ``nterms`` and ``variance_fraction`` are both given, or the
        eigensolver or truncation rule rejects the request.
    """
    fitted = fit_snapshot_basis(
        samples,
        bkd,
        nterms=nterms,
        variance_fraction=variance_fraction,
        center=center,
        metric=metric,
        eigensolver=eigensolver,
    )
    return PrecomputedKLE(
        fitted.eigenvalues,
        fitted.basis,
        fitted.mean,
        sigma=sigma,
        use_log=use_log,
        bkd=bkd,
    )
