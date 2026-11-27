r"""Reading a KLE basis as a reduction rather than as an expansion.

A KLE and a PCA encoder hold the same basis, mean and spectrum, and
traverse them in opposite directions.

The expansion runs coefficients to field,

.. math:: f = \bar{f} + \sum_i \sqrt{\lambda_i}\, \phi_i z_i,

where :math:`z` is standardized -- mean zero, unit variance -- so the
:math:`\sqrt{\lambda}` scaling is what gives a realization its
covariance. The encoder runs field to coordinates and back,

.. math:: z = V^T M (f - \bar{f}), \qquad f = V z + \bar{f},

where :math:`z` is a coordinate rather than a standardized variable, so
the basis is used unweighted and no :math:`\sqrt{\lambda}` appears.

:class:`KLEEncoder` supplies the second over any object satisfying
:class:`ExpansionBasisProtocol` -- every KLE in
:mod:`pyapprox.randomfields` does, structurally -- so a basis solved
once can be used either way without being rebuilt.
:func:`fit_kle_encoder` fits the basis with
:func:`~pyapprox.linalg.lowrank.pod.fit_snapshot_basis` directly.

**Composition rather than more methods on the KLE.** The two readings do
not always coincide: a KLE may exponentiate its expansion, and then its
decode is not linear and no linear projection inverts it. Adding
``encode`` to that class would mean shipping a method whose only job in
the lognormal case is to refuse, and an ``isinstance`` check would pass
for an object that raises on use. Keeping the encoder separate makes the
capability's absence a fact about which objects exist: a lognormal KLE
simply has no encoder.

The basis is shared rather than copied, so the two views cannot drift.
"""

from typing import (
    Generic,
    Iterator,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from pyapprox.linalg.inner_product import (
    EuclideanInnerProduct,
    InnerProductProtocol,
    RowSeparableMetric,
    m_orthonormality_drift,
    m_orthonormality_drift_from_blocks,
)
from pyapprox.linalg.lowrank.basis_operator import (
    BasisOperatorProtocol,
    as_basis_operator,
)
from pyapprox.linalg.lowrank.basis_sinks import BasisSinkProtocol
from pyapprox.linalg.lowrank.pod import SnapshotBasis, fit_snapshot_basis
from pyapprox.linalg.lowrank.snapshot_eigensolvers import (
    SnapshotEigenSolverProtocol,
)
from pyapprox.linalg.lowrank.snapshot_sources import rows_per_block
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class ExpansionBasisProtocol(Protocol, Generic[Array]):
    r"""The part of an expansion :class:`KLEEncoder` reads.

    A mean :math:`\bar{f}` and an unweighted basis :math:`V`; the
    spectrum and the generative call are not needed to project, so they
    are not asked for. Every KLE in :mod:`pyapprox.randomfields`
    satisfies it structurally.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nterms(self) -> int:
        """Return the number of basis vectors."""
        ...

    def eigenvectors(self) -> Array:
        """Return the unweighted basis, shape ``(nstates, nterms)``."""
        ...

    def mean_field(self) -> Array:
        """Return the mean, shape ``(nstates,)``."""
        ...


@runtime_checkable
class _BlockIterableBasis(Protocol, Generic[Array_co]):
    """A basis that can be read a row block at a time.

    ``BasisOperatorProtocol`` does not require this: a resident basis
    has no blocks to offer and would have to invent them, and the
    operations the protocol does require -- the contractions -- work
    without it. Iterating is an extra a streamed implementation has.

    Parameterized by the covariant ``Array_co`` because the element
    type appears only in the return: a protocol that only produces
    arrays is satisfied by one producing a more specific array, which
    an invariant parameter would reject.
    """

    def blocks(
        self, max_bytes: Optional[int] = None
    ) -> Iterator[Tuple[slice, Array_co]]: ...


@runtime_checkable
class _OperatorBackedKLE(Protocol, Generic[Array]):
    """A KLE that can hand over its basis as operations.

    :class:`ExpansionBasisProtocol` requires only
    ``eigenvectors() -> Array``, which materializes. That is the right
    requirement for it: most expansions build their basis from a kernel
    eigenproblem or a closed form that is resident anyway, so an
    operator accessor on them would return an ``ArrayBasis`` wrapping
    the array they already hold.

    The two that can do better -- an expansion handed a basis, or one
    built from snapshots into a sink -- say so by having this method,
    and are asked with ``isinstance`` rather than by sniffing. Without
    it the basis is wrapped as an array, which is correct and is what
    the majority case wants.
    """

    def basis(self) -> BasisOperatorProtocol[Array]: ...


@runtime_checkable
class _ExponentiatingKLE(Protocol):
    """A KLE that can report whether it exponentiates its expansion.

    Not every KLE has the capability to report, and one that cannot has
    nothing to exponentiate -- the flag only exists on the classes that
    implement it. Declared as a protocol so the question is asked by
    ``isinstance`` rather than by sniffing for an attribute.
    """

    def use_log(self) -> bool: ...


class KLEEncoder(Generic[Array]):
    r"""The reductive reading of a KLE basis.

    .. math::
        z = V^T M (f - \bar{f}), \qquad f = V z + \bar{f}

    Uses the *unweighted* basis, so a latent coordinate is the projection
    itself. The generative side scales by :math:`\sqrt{\lambda}` instead,
    because its argument is a standardized random coefficient rather than
    a coordinate; the two readings therefore have different units and
    ``decode`` is deliberately not ``kle(z)``.

    Parameters
    ----------
    kle : ExpansionBasisProtocol[Array]
        The basis to read reductively. Held rather than copied, so this
        view cannot drift from the expansion it came from.
    metric : InnerProductProtocol, optional
        The inner product the basis is orthonormal in. None means
        Euclidean. Passing the wrong one makes ``encode`` something
        other than a projection: it stops being idempotent and stops
        returning the nearest point in the subspace, with no error, so
        it must be the metric the basis was *built* in.
        :meth:`is_isometry` is the check for this, and answers False
        when the pairing is wrong.
    orthonormality_tol : float
        Tolerance on :math:`\|V^T M V - I\|_F` below which
        :meth:`is_isometry` reports True. Named to match
        :class:`~pyapprox.surrogates.operatorlearning.encoders.GramProjectionEncoder`,
        which takes the same argument for the same purpose.

    Raises
    ------
    TypeError
        If ``kle`` does not satisfy ``ExpansionBasisProtocol``.
    ValueError
        If ``kle`` exponentiates its expansion. A lognormal decode is
        not linear, so no linear projection inverts it. Build the
        encoder over the Gaussian basis being exponentiated and take
        logs before encoding.
    """

    def __init__(
        self,
        kle: ExpansionBasisProtocol[Array],
        metric: Optional[InnerProductProtocol[Array]] = None,
        orthonormality_tol: float = 1e-10,
    ) -> None:
        if not isinstance(kle, ExpansionBasisProtocol):
            raise TypeError(
                f"kle must satisfy ExpansionBasisProtocol, got {type(kle).__name__}"
            )
        if isinstance(kle, _ExponentiatingKLE) and kle.use_log():
            raise ValueError(
                f"{type(kle).__name__} exponentiates its expansion, so "
                "its decode is not linear and no linear projection "
                "inverts it. Encode against the Gaussian basis it "
                "exponentiates, taking logs of the samples first."
            )
        self._kle = kle
        self._metric = metric
        self._bkd = kle.bkd()
        self._orthonormality_tol = orthonormality_tol
        # Taken from the expansion when it has one to give, so a basis
        # held out of core stays that way; wrapped from the array
        # otherwise, which is what the expansions that build their
        # basis from a resident eigenproblem would produce anyway.
        self._basis_operator = (
            kle.basis()
            if isinstance(kle, _OperatorBackedKLE)
            else as_basis_operator(kle.eigenvectors(), self._bkd)
        )
        nstates = self._basis_operator.nstates()
        if metric is not None and metric.nstates() != nstates:
            raise ValueError(
                f"metric is defined on {metric.nstates()} states but the "
                f"basis has {nstates} rows"
            )
        drift_metric = (
            EuclideanInnerProduct(nstates, self._bkd) if metric is None else metric
        )
        self._drift = self._compute_drift(drift_metric)

    def _compute_drift(self, drift_metric: InnerProductProtocol[Array]) -> float:
        r"""Return :math:`\|V^T M V - I\|_F` without holding V if possible.

        The Gram contracts over rows, so it accumulates over row blocks
        whenever the metric acts on a block without reaching outside it
        -- which the Euclidean and diagonal metrics do and an assembled
        mass matrix does not. Both conditions have to hold: a basis that
        can supply blocks, and a metric that can be applied to one.

        Falling back materializes, which is what the expansions that
        build their basis from a resident eigenproblem do anyway. So the
        cost is paid only where it was already being paid.
        """
        basis = self._basis_operator
        if isinstance(drift_metric, RowSeparableMetric) and isinstance(
            basis, _BlockIterableBasis
        ):
            return m_orthonormality_drift_from_blocks(
                basis.blocks(), drift_metric, basis.nterms(), self._bkd
            )
        return m_orthonormality_drift(basis.to_array(), drift_metric, self._bkd)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def kle(self) -> ExpansionBasisProtocol[Array]:
        """Return the wrapped expansion."""
        return self._kle

    def metric(self) -> Optional[InnerProductProtocol[Array]]:
        """Return the inner product the basis is orthonormal in."""
        return self._metric

    def orthonormality_drift(self) -> float:
        r"""Return :math:`\|V^T M V - I\|_F`, zero for an isometry.

        Computed once at construction, matching
        :class:`~pyapprox.surrogates.operatorlearning.encoders.GramProjectionEncoder`.
        A KLE's basis is fixed at its own construction -- no class here
        exposes a setter, and extending a Nystrom basis to new points
        yields a new expansion rather than mutating one -- so there is
        nothing for a cached value to go stale against.
        """
        return self._drift

    def is_isometry(self) -> bool:
        r"""Whether encoding preserves the norm the basis was built in.

        True when :math:`V^T M V = I` to within the constructor's
        ``orthonormality_tol``, which makes
        :math:`\|f - \bar{f}\|_M = \|z\|_2` and lets a consumer treat a
        coefficient residual as a field error.

        Computed rather than assumed. ``ExpansionBasisProtocol``
        promises nothing about orthonormality -- an expansion built from
        a precomputed basis accepts any array, a Nystrom extension moves
        a basis to points where orthonormality need not survive, and a
        basis built in one metric may be handed another here. Returning
        True on the strength of the usual case would be a lie in exactly
        the situations this method exists to detect.

        What the protocol does not promise is mutability either, and no
        KLE in ``randomfields`` exposes a basis setter, so the answer is
        computed once at construction. An implementation that recomputed
        its basis would already make ``full_dim`` and ``mean`` shift
        under a caller; this method is not where that would be caught.
        """
        return self.orthonormality_drift() < self._orthonormality_tol

    def full_dim(self) -> int:
        """Dimension of the space the basis lives in."""
        return int(self._kle.eigenvectors().shape[0])

    def latent_dim(self) -> int:
        """Dimension of the reduced space."""
        return self._kle.nterms()

    def basis(self) -> Array:
        """The unweighted basis, ``(full_dim, latent_dim)``."""
        return self._kle.eigenvectors()

    def mean(self) -> Array:
        """The mean, shape ``(full_dim, 1)``.

        Column-shaped for the samples-are-columns convention, where the
        KLE's own ``mean_field`` is 1-D to match ``eigenvectors``.
        """
        return self._kle.mean_field()[:, None]

    def encode(self, samples: Array) -> Array:
        r"""Full to latent, :math:`z = V^T M (f - \bar{f})`.

        Parameters
        ----------
        samples : Array
            Shape ``(full_dim, nsamples)``.

        Returns
        -------
        Array
            Shape ``(latent_dim, nsamples)``.
        """
        if samples.ndim != 2:
            raise ValueError(
                f"samples must be 2D (full_dim, nsamples), got ndim={samples.ndim}"
            )
        centered = samples - self.mean()
        if self._metric is not None:
            centered = self._metric.apply(centered)
        return self._bkd.dot(self.basis().T, centered)

    def decode(self, latents: Array) -> Array:
        r"""Latent to full, :math:`f = V z + \bar{f}`.

        Parameters
        ----------
        latents : Array
            Shape ``(latent_dim, nsamples)``.

        Returns
        -------
        Array
            Shape ``(full_dim, nsamples)``.
        """
        if latents.ndim != 2:
            raise ValueError(
                f"latents must be 2D (latent_dim, nsamples), got ndim={latents.ndim}"
            )
        return self._bkd.dot(self.basis(), latents) + self.mean()

    def decode_at(self, latents: Array, rows: Sequence[int]) -> Array:
        r"""Decode at selected states only, shape ``(len(rows), nsamples)``.

        :math:`f = Vz + \bar{f}` has no coupling across rows -- row
        :math:`i` of the result uses row :math:`i` of :math:`V` and of
        :math:`\bar{f}`, and nothing else -- so a caller wanting the
        field at a few thousand of :math:`10^7` mesh points can have
        exactly those, rather than the whole field followed by a
        subscript.

        What that is for: plotting a mode or a realization on a coarse
        subsample, probing a field at sensor locations, and any
        interactive use where the full decode would be the largest
        object in the session and most of it would never be looked at.

        ``rows`` may be in any order and may repeat; the result follows
        the order given, so a caller can pass the point ordering its
        plot wants.

        Parameters
        ----------
        latents : Array
            Shape ``(latent_dim, nsamples)``.
        rows : sequence of int
            States to evaluate at, indices into ``full_dim``.

        Returns
        -------
        Array
            Shape ``(len(rows), nsamples)``.
        """
        if latents.ndim != 2:
            raise ValueError(
                f"latents must be 2D (latent_dim, nsamples), got ndim={latents.ndim}"
            )
        wanted = self._bkd.asarray(list(rows), dtype=int)
        basis_rows = self._basis_operator.rows(list(rows))
        return self._bkd.dot(basis_rows, latents) + self.mean()[wanted, :]

    def decode_to_sink(
        self,
        latents: Array,
        sink: BasisSinkProtocol[Array],
        max_bytes: Optional[int] = None,
    ) -> BasisOperatorProtocol[Array]:
        r"""Decode every field into ``sink``, a row block at a time.

        :meth:`decode` returns ``(full_dim, nsamples)``, which for a
        fine mesh and a full set of snapshots is larger than the data
        the basis was built from. This writes the same values somewhere
        that need not be memory, holding one block of them at a time.

        The sink is sized ``(full_dim, nsamples)``: its second
        dimension carries the snapshot count here rather than a term
        count, which the sink neither knows nor needs to -- it stores
        an ``(nstates, k)`` array and never interprets ``k``.

        Parameters
        ----------
        latents : Array
            Shape ``(latent_dim, nsamples)``.
        sink : BasisSinkProtocol[Array]
            Where the fields go, sized ``(full_dim, nsamples)``.
        max_bytes : int, optional
            Byte budget per row block. None lets the basis choose.

        Returns
        -------
        BasisOperatorProtocol[Array]
            Whatever the sink finalized to. Its ``rows`` reads
            individual states back out, so a field written here can be
            plotted later without being reconstructed again.
        """
        if latents.ndim != 2:
            raise ValueError(
                f"latents must be 2D (latent_dim, nsamples), got ndim={latents.ndim}"
            )
        if int(latents.shape[0]) != self.latent_dim():
            raise ValueError(
                f"latents has {latents.shape[0]} rows but the basis has "
                f"{self.latent_dim()} terms"
            )
        if sink.nstates() != self.full_dim():
            raise ValueError(
                f"sink is sized for {sink.nstates()} states but the "
                f"basis has {self.full_dim()}"
            )
        if sink.nterms() != int(latents.shape[1]):
            raise ValueError(
                f"sink is sized for {sink.nterms()} columns but there "
                f"are {latents.shape[1]} fields to write"
            )
        mean = self.mean()
        for rows, block in self._basis_blocks(max_bytes):
            sink.write(rows, self._bkd.dot(block, latents) + mean[rows, :])
        return sink.finalize()

    def _basis_blocks(self, max_bytes: Optional[int]) -> Iterator[Tuple[slice, Array]]:
        """Yield row blocks of the basis, whatever backs it.

        A streamed basis blocks itself -- that is what it is for. A
        resident one has no natural blocking and would have to invent
        it, so the blocking is done here instead, which keeps a decode
        to a sink available for a basis that happens to fit.
        """
        basis = self._basis_operator
        if isinstance(basis, _BlockIterableBasis):
            yield from basis.blocks(max_bytes)
            return
        array = basis.to_array()
        nstates = basis.nstates()
        nrows = rows_per_block(basis.nterms(), array.dtype, max_bytes)
        for start in range(0, nstates, nrows):
            stop = min(start + nrows, nstates)
            yield slice(start, stop), array[start:stop, :]

    def decode_std(self, std_latents: Array) -> Array:
        r"""Propagate latent std to full space, without the mean shift.

        :math:`\sigma_f = \sqrt{V^2 \sigma_z^2}`, which assumes the
        latent coordinates are uncorrelated. Exact when their covariance
        is diagonal, an under-estimate otherwise, and stated here rather
        than hidden because the result has the shape and units of a
        standard deviation either way.
        """
        return self._bkd.sqrt(self._bkd.dot(self.basis() ** 2, std_latents**2))

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(full_dim={self.full_dim()}, "
            f"latent_dim={self.latent_dim()})"
        )


def fit_kle_encoder(
    samples: Array,
    bkd: Backend[Array],
    latent_dim: Optional[int] = None,
    variance_fraction: Optional[float] = None,
    center: bool = True,
    metric: Optional[InnerProductProtocol[Array]] = None,
    eigensolver: Optional[SnapshotEigenSolverProtocol[Array]] = None,
) -> KLEEncoder[Array]:
    """Build an encoder from snapshots in one call.

    Fits the basis with
    :func:`~pyapprox.linalg.lowrank.pod.fit_snapshot_basis` and reads it
    reductively. Deliberately a function rather than a fitter class: the
    three things that genuinely vary here -- the metric, the
    eigensolver, and the truncation policy -- are already injectable
    abstractions, so a fitter would have nothing left to choose between.
    Given those, the basis is determined rather than estimated, which is
    what separates this from the coefficient fitters elsewhere in
    ``surrogates``.

    Centering defaults to True: a reduction is almost always taken about
    the data's mean.

    Parameters
    ----------
    samples : Array
        Shape ``(full_dim, nsamples)``, one snapshot per column.
    bkd : Backend[Array]
        Computational backend.
    latent_dim : int, optional
        Number of modes to keep. Exclusive with ``variance_fraction``;
        with neither, every mode carrying variance is kept.
    variance_fraction : float, optional
        Keep the fewest modes carrying this fraction of the variance.
    center : bool
        Subtract the sample mean before decomposing.
    metric : InnerProductProtocol, optional
        The inner product the basis is orthonormal in, and the one
        ``encode`` projects with. None means Euclidean, which biases the
        basis toward wherever a non-uniform mesh is refined.
    eigensolver : SnapshotEigenSolverProtocol, optional
        How the basis is extracted. Defaults to the solver matching the
        metric.

    Returns
    -------
    KLEEncoder[Array]
        Wrapping the fitted basis, reachable through
        :meth:`KLEEncoder.kle`.
    """
    fitted = fit_snapshot_basis(
        samples,
        bkd,
        nterms=latent_dim,
        variance_fraction=variance_fraction,
        center=center,
        metric=metric,
        eigensolver=eigensolver,
    )
    return KLEEncoder(FittedExpansionBasis(fitted, bkd), metric)


class FittedExpansionBasis(Generic[Array]):
    """A :class:`~pyapprox.linalg.lowrank.pod.SnapshotBasis` as an expansion.

    Satisfies :class:`ExpansionBasisProtocol`, so a fitted basis can be
    read by :class:`KLEEncoder`, and also reports the spectrum of the
    fit.

    Parameters
    ----------
    fitted : SnapshotBasis[Array]
        The result of a snapshot fit.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, fitted: SnapshotBasis[Array], bkd: Backend[Array]) -> None:
        if not isinstance(fitted, SnapshotBasis):
            raise TypeError(
                f"fitted must be a SnapshotBasis, got {type(fitted).__name__}"
            )
        self._fitted = fitted
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nterms(self) -> int:
        """Return the number of basis vectors."""
        return self._fitted.nterms()

    def eigenvectors(self) -> Array:
        """Return the unweighted basis, shape ``(nstates, nterms)``."""
        return self._fitted.basis

    def mean_field(self) -> Array:
        """Return the mean subtracted before fitting, shape ``(nstates,)``."""
        return self._fitted.mean

    def eigenvalues(self) -> Array:
        """Return the sample-covariance eigenvalues, shape ``(nterms,)``."""
        return self._fitted.eigenvalues

    def singular_values(self) -> Array:
        """Return the singular values of the snapshots, shape ``(nterms,)``."""
        return self._fitted.singular_values

    def snapshot_basis(self) -> SnapshotBasis[Array]:
        """Return the wrapped fit."""
        return self._fitted

    def __repr__(self) -> str:
        return f"{type(self).__name__}(nterms={self.nterms()})"
