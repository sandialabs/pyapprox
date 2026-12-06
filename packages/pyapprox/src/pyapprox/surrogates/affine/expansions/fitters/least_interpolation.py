"""Least orthogonal interpolation of data at given points.

The interpolant lies in the least space of the points (de Boor and Ron)
measured in an orthonormal basis: of all interpolants, the one whose
expansion stops at the lowest degree, with the highest-degree part of
least norm. It is computed by a block-pivoted LU of the points-by-basis
matrix with a rank-revealing QR rule on the column blocks of each degree
(:class:`~pyapprox.polynomials.leja.interpolation_system.
PivotedInterpolationSystem`).

:class:`LeastInterpolationFitter` interpolates all points at once.
:class:`LeastInterpolant` adds points and basis functions to an
interpolant already computed, without refactoring what it has.
"""

from typing import Generic, List, Optional, Protocol, Self, runtime_checkable

from pyapprox.linalg.pivoted_lu import RankRevealingQR
from pyapprox.polynomials.leja.interpolation_system import (
    ColumnBlockingProtocol,
    FixedBlocking,
    PivotedInterpolationSystem,
)
from pyapprox.polynomials.leja.protocols import LejaWeightingProtocol
from pyapprox.surrogates.affine.expansions.fitters.results import (
    DirectSolverResult,
)
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class LeastInterpolationExpansionProtocol(Protocol, Generic[Array]):
    """An expansion as least orthogonal interpolation uses it."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nterms(self) -> int:
        """Return the number of basis functions."""
        ...

    def basis_matrix(self, samples: Array) -> Array:
        """Return the basis at ``samples`` (nvars, nsamples).

        Shape: (nsamples, nterms)
        """
        ...

    def with_params(self, params: Array) -> Self:
        """Return a copy with coefficients ``params`` (nterms, nqoi)."""
        ...

    def __call__(self, samples: Array) -> Array:
        """Evaluate at ``samples`` (nvars, nsamples). Shape: (nqoi, nsamples)"""
        ...


def _as_2d_values(bkd: Backend[Array], values: Array, nsamples: int) -> Array:
    """Return ``values`` as (nqoi, nsamples), accepting (nsamples,)."""
    if values.ndim == 1:
        values = bkd.reshape(values, (1, -1))
    if values.ndim != 2 or int(values.shape[1]) != nsamples:
        raise ValueError(
            f"values must have shape (nqoi, {nsamples}), got {tuple(values.shape)}"
        )
    return values


def _check_expansion(expansion: object) -> None:
    if not isinstance(expansion, LeastInterpolationExpansionProtocol):
        raise TypeError(
            "expansion must satisfy LeastInterpolationExpansionProtocol, got "
            f"{type(expansion).__name__}"
        )


def _check_blocking(blocking: object) -> None:
    if not isinstance(blocking, ColumnBlockingProtocol):
        raise TypeError(
            "blocking must satisfy ColumnBlockingProtocol, got "
            f"{type(blocking).__name__}"
        )


class LeastInterpolationFitter(Generic[Array]):
    """Interpolate data at all points at once by least orthogonal
    interpolation.

    Every point is a row of one factorization, which continues until each
    is a pivot. The expansion's basis must hold enough functions to reach
    that many pivots. Pivots within a column block are chosen by
    :class:`~pyapprox.linalg.pivoted_lu.RankRevealingQR`, whose rotations
    make the part of the interpolant in a partly consumed block the least
    one; the blocking alone selects the variant (degree blocks for least
    orthogonal interpolation, single columns for the Leja ordering).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    blocking : ColumnBlockingProtocol
        The column blocks of the expansions this fitter is given, e.g.
        :class:`~pyapprox.polynomials.leja.interpolation_system.
        TotalDegreeBlocking` of their basis.
    weighting : LejaWeightingProtocol[Array], optional
        Row weights. They do not change the interpolant, only the
        conditioning of the factors. None for unit weights.
    atol, rtol : float
        A pivot smaller than ``atol + rtol`` times the largest so far
        ends the factorization.

    Raises
    ------
    TypeError
        If ``blocking`` does not satisfy :class:`ColumnBlockingProtocol`.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        blocking: ColumnBlockingProtocol,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        atol: float = 0.0,
        rtol: float = 1e-12,
    ) -> None:
        _check_blocking(blocking)
        self._bkd = bkd
        self._blocking = blocking
        self._weighting = weighting
        self._pivot_rule = RankRevealingQR(bkd)
        self._atol = atol
        self._rtol = rtol

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def system(
        self,
        expansion: LeastInterpolationExpansionProtocol[Array],
        samples: Array,
    ) -> PivotedInterpolationSystem[Array]:
        """Return the factored system interpolating at every point of
        ``samples`` (nvars, nsamples).

        Raises
        ------
        TypeError
            If ``expansion`` does not satisfy
            :class:`LeastInterpolationExpansionProtocol`.
        ValueError
            If the basis cannot reach one pivot per point: too few
            functions for the points, or points repeated.
        """
        _check_expansion(expansion)
        system = PivotedInterpolationSystem(
            self._bkd,
            expansion.basis_matrix,
            samples,
            weighting=self._weighting,
            pivot_rule=self._pivot_rule,
            blocking=self._blocking,
            atol=self._atol,
            rtol=self._rtol,
        ).selected(int(samples.shape[1]))
        if system.npivots() < system.nsamples():
            raise ValueError(
                f"the basis interpolates at only {system.npivots()} of "
                f"{system.nsamples()} points: {system.termination_message()}"
            )
        return system

    def fit(
        self,
        expansion: LeastInterpolationExpansionProtocol[Array],
        samples: Array,
        values: Array,
    ) -> DirectSolverResult[Array, LeastInterpolationExpansionProtocol[Array]]:
        """Return the least orthogonal interpolant of ``values`` at
        ``samples``.

        Parameters
        ----------
        expansion : LeastInterpolationExpansionProtocol[Array]
            Supplies the basis; the result is a copy with coefficients.
        samples : Array
            Interpolation points. Shape: (nvars, nsamples)
        values : Array
            Data. Shape: (nqoi, nsamples) or (nsamples,) for nqoi=1.

        Returns
        -------
        DirectSolverResult
            The interpolant and its coefficients (nterms, nqoi); those
            past the consumed column blocks are zero.

        Raises
        ------
        ValueError
            As :meth:`system`, or if ``values`` has the wrong shape.
        """
        values = _as_2d_values(self._bkd, values, int(samples.shape[1]))
        params = self.system(expansion, samples).coefficients(values)
        return DirectSolverResult(
            surrogate=expansion.with_params(params), params=params
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(blocking={self._blocking!r}, "
            f"weighting={type(self._weighting).__name__})"
        )


class LeastInterpolant(Generic[Array]):
    """A least orthogonal interpolant grown by points and basis functions.

    Each added point becomes a node in the first column block where it
    does not vanish on the free directions, and the blocks after it are
    not refactored; adding points one at a time gives the interpolant of
    all of them at once. Each extension of the basis is one new column
    block. The interpolation spaces are nested: each contains the last.

    Parameters
    ----------
    expansion : LeastInterpolationExpansionProtocol[Array]
        Supplies the basis and the backend.
    blocking : ColumnBlockingProtocol
        The column blocks of ``expansion``'s basis.
    weighting, atol, rtol
        As :class:`LeastInterpolationFitter`, whose pivot rule this shares;
        adding a node needs that rule's rotations.

    Raises
    ------
    TypeError
        If ``expansion`` or ``blocking`` does not satisfy its protocol.
    ValueError
        If ``blocking`` does not fit ``expansion``'s basis.
    """

    def __init__(
        self,
        expansion: LeastInterpolationExpansionProtocol[Array],
        blocking: ColumnBlockingProtocol,
        weighting: Optional[LejaWeightingProtocol[Array]] = None,
        atol: float = 0.0,
        rtol: float = 1e-12,
    ) -> None:
        _check_expansion(expansion)
        _check_blocking(blocking)
        self._expansion = expansion
        self._bkd = expansion.bkd()
        self._weighting = weighting
        self._pivot_rule = RankRevealingQR(self._bkd)
        self._atol = atol
        self._rtol = rtol
        self._blocking = blocking
        # The blocks of the current basis: the blocking's, then one per
        # extension. They shape the first factorization only; after it the
        # system adds each extension's block itself.
        self._widths: List[int] = blocking.widths(expansion.nterms())
        self._system: Optional[PivotedInterpolationSystem[Array]] = None
        self._values: Optional[Array] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nsamples(self) -> int:
        """Return the number of interpolation points."""
        return 0 if self._system is None else self._system.nsamples()

    def system(self) -> PivotedInterpolationSystem[Array]:
        """Return the factored system.

        Raises
        ------
        ValueError
            Before the first :meth:`add_samples`.
        """
        if self._system is None:
            raise ValueError("no samples yet; call add_samples first")
        return self._system

    def values(self) -> Array:
        """Return the data at every point. Shape: (nqoi, nsamples)

        Raises
        ------
        ValueError
            Before the first :meth:`add_samples`.
        """
        if self._values is None:
            raise ValueError("no samples yet; call add_samples first")
        return self._values

    def add_samples(self, samples: Array, values: Array) -> None:
        """Interpolate also ``values`` at ``samples``.

        Parameters
        ----------
        samples : Array
            New points. Shape: (nvars, nnew)
        values : Array
            Data there. Shape: (nqoi, nnew) or (nnew,) for nqoi=1.

        Raises
        ------
        ValueError
            If the basis cannot interpolate at every point (too few
            functions, or a point repeated), or ``values`` has the wrong
            shape or number of QoI. The interpolant is then unchanged.
        """
        bkd = self._bkd
        values = _as_2d_values(bkd, values, int(samples.shape[1]))
        if self._system is None or self._values is None:
            system = self._first_system(samples)
            all_values = values
        else:
            if int(values.shape[0]) != int(self._values.shape[0]):
                raise ValueError(
                    f"values must have {int(self._values.shape[0])} QoI, got "
                    f"{int(values.shape[0])}"
                )
            system = self._system.with_nodes(samples)
            all_values = bkd.concatenate([self._values, values], axis=1)
        if system.npivots() < system.nsamples():
            raise ValueError(
                f"the basis interpolates at only {system.npivots()} of "
                f"{system.nsamples()} points: {system.termination_message()}"
            )
        self._system, self._values = system, all_values

    def _first_system(self, samples: Array) -> PivotedInterpolationSystem[Array]:
        return PivotedInterpolationSystem(
            self._bkd,
            self._expansion.basis_matrix,
            samples,
            weighting=self._weighting,
            pivot_rule=self._pivot_rule,
            blocking=FixedBlocking(self._widths),
            atol=self._atol,
            rtol=self._rtol,
        ).selected(int(samples.shape[1]))

    def extend_basis(
        self, expansion: LeastInterpolationExpansionProtocol[Array]
    ) -> None:
        """Use ``expansion``, whose basis extends the current one by one
        column block; the interpolant is recomputed in the larger space
        without refactoring the current blocks.

        Raises
        ------
        TypeError
            If ``expansion`` does not satisfy
            :class:`LeastInterpolationExpansionProtocol`.
        ValueError
            If its leading basis functions are not the current ones.
        """
        _check_expansion(expansion)
        nold, nnew = self._expansion.nterms(), expansion.nterms()
        if nnew < nold:
            raise ValueError(f"the new basis has {nnew} functions, fewer than {nold}")
        if self._system is not None:
            self._system = self._system.with_basis(expansion.basis_matrix)
        if nnew > nold:
            self._widths = self._widths + [nnew - nold]
        self._expansion = expansion

    def surrogate(self) -> LeastInterpolationExpansionProtocol[Array]:
        """Return the current expansion with the interpolant's coefficients.

        Raises
        ------
        ValueError
            Before the first :meth:`add_samples`.
        """
        coef = self.system().coefficients(self.values())
        return self._expansion.with_params(coef)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(nsamples={self.nsamples()}, "
            f"blocking={self._blocking!r})"
        )
