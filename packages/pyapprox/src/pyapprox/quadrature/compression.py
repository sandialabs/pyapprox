r"""Compressing a quadrature rule to one with as many nodes as moments.

A rule :math:`(x_i, w_i)_{i=1}^{M}` is compressed for a basis
:math:`\{p_j\}_{j=1}^{n}` by choosing :math:`n \ll M` candidate nodes and
solving the non-negative least-squares problem

.. math::

    \min_{v \geq 0} \| P_c^\top v - m \|_2, \qquad m = P^\top w,

where :math:`P` holds the basis at all nodes and :math:`P_c` at the
candidates. The compressed rule integrates the basis's span (degree
:math:`2N` products, for a Gram matrix of degree :math:`N`) as the
original did, with positive weights, on about :math:`n` nodes; a
Galerkin solve then costs that many evaluations instead of :math:`M`.

Pass the degree-:math:`2N` basis to keep degree-:math:`N` Gram matrices:
matching the degree-:math:`N` moments alone does not. The basis should be
orthonormal under the original rule: a monomial or Chebyshev basis on a
thin or curved domain is so ill-conditioned there that the moments do not
determine the rule to rounding, and the compressed Gram matrices are then
wrong by far more.

Rules are arrays, as elsewhere in :mod:`pyapprox.quadrature`: points
(nvars, nsamples) and probability weights (nsamples,). Which density the
basis is orthonormal for is the caller's to pair with the rule.

Candidate selection and the NNLS solver are injected, through protocols
this module owns. Every node is a candidate by default
(:class:`AllCandidates`);
:class:`pyapprox.polynomials.leja.candidates.LejaSeededCandidates`
proposes the rows a row-pivoted LU of :math:`P` selects (a weighted Leja
sequence, from which a positive rule usually exists nearby) plus random
rows. The solvers are in :mod:`pyapprox.linalg.nnls`.
"""

from dataclasses import dataclass
from typing import Generic, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class NNLSResultProtocol(Protocol, Generic[Array_co]):
    """What the compressor reads from a non-negative least-squares solve."""

    @property
    def weights(self) -> Array_co:
        """The non-negative solution. Shape: (ncols,)"""
        ...

    @property
    def relative_residual(self) -> float:
        """The residual norm relative to the target's norm."""
        ...


@runtime_checkable
class NNLSSolverProtocol(Protocol, Generic[Array]):
    r"""Solves :math:`\min_{x \geq 0} \|A x - d\|_2`.

    :class:`pyapprox.linalg.nnls.ScipyNNLS` and
    :class:`pyapprox.linalg.nnls.EarlyStoppingLawsonHanson` satisfy it.
    """

    def solve(self, matrix: Array, target: Array) -> NNLSResultProtocol[Array]:
        """Return the solution for ``matrix`` (m, n) and ``target`` (m,)."""
        ...


@runtime_checkable
class CompressionBasisProtocol(Protocol, Generic[Array]):
    """The basis whose moments a compressed rule keeps."""

    def __call__(self, samples: Array) -> Array:
        """Return the basis at ``samples`` (nvars, nsamples).

        Shape: (nsamples, nterms)
        """
        ...


@runtime_checkable
class CandidateSelectorProtocol(Protocol, Generic[Array]):
    """Chooses candidate nodes from a rule's basis values."""

    def select(self, values: Array) -> Array:
        """Return candidate row indices of ``values`` (nsamples, nterms)."""
        ...


class AllCandidates(Generic[Array]):
    """Every node of the rule is a candidate.

    The NNLS solve then runs on all the rule's nodes; a selector that
    proposes fewer (e.g. :class:`pyapprox.polynomials.leja.candidates.
    LejaSeededCandidates`) makes it cheaper for large rules.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def select(self, values: Array) -> Array:
        """Return every row index of ``values`` (nsamples, nterms)."""
        return self._bkd.arange(int(values.shape[0]), dtype=self._bkd.index_dtype())

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


@dataclass(frozen=True)
class CompressionDiagnostics(Generic[Array]):
    r"""How well a compressed rule matches the moments.

    Attributes
    ----------
    relative_residual : float
        :math:`\|P_c^\top v - m\| / \|m\|`.
    nterms : int
        Number of moments matched.
    indices : Array
        Indices of the kept points in the original rule. Shape: (nsamples,)
    """

    relative_residual: float
    nterms: int
    indices: Array


class MomentCompressor(Generic[Array]):
    r"""Compresses a rule against a basis's moments.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    solver : NNLSSolverProtocol
        The non-negative least-squares solver, e.g.
        :class:`pyapprox.linalg.nnls.ScipyNNLS` (to the full solution) or
        :class:`pyapprox.linalg.nnls.EarlyStoppingLawsonHanson`.
    selector : CandidateSelectorProtocol, optional
        Defaults to :class:`AllCandidates`.
    chunk : int
        Samples at which the basis is evaluated at once.

    Raises
    ------
    TypeError
        If ``selector`` or ``solver`` does not satisfy its protocol.
    ValueError
        If ``chunk`` is not positive.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        solver: NNLSSolverProtocol[Array],
        selector: Optional[CandidateSelectorProtocol[Array]] = None,
        chunk: int = 20_000,
    ) -> None:
        selector = AllCandidates(bkd) if selector is None else selector
        if not isinstance(selector, CandidateSelectorProtocol):
            raise TypeError("selector must satisfy CandidateSelectorProtocol")
        if not isinstance(solver, NNLSSolverProtocol):
            raise TypeError("solver must satisfy NNLSSolverProtocol")
        if chunk < 1:
            raise ValueError(f"chunk must be positive, got {chunk}")
        self._bkd = bkd
        self._selector = selector
        self._solver = solver
        self._chunk = chunk

    def _values(self, basis: CompressionBasisProtocol[Array], samples: Array) -> Array:
        nsamples = int(samples.shape[1])
        parts = [
            basis(samples[:, start : start + self._chunk])
            for start in range(0, nsamples, self._chunk)
        ]
        return self._bkd.vstack(parts)

    def compress(
        self,
        points: Array,
        weights: Array,
        basis: CompressionBasisProtocol[Array],
    ) -> Tuple[Tuple[Array, Array], CompressionDiagnostics[Array]]:
        """Return the compressed rule and how well it matches the moments.

        Discard the diagnostics when only the rule is needed:
        ``(points, weights), _ = compressor.compress(points, weights, basis)``.

        Parameters
        ----------
        points : Array
            The rule's points. Shape: (nvars, nsamples)
        weights : Array
            Its probability weights. Shape: (nsamples,)
        basis : CompressionBasisProtocol[Array]
            Samples (nvars, n) to values (n, nterms).

        Returns
        -------
        rule : Tuple[Array, Array]
            A subset of ``points`` (nvars, nkept) and positive weights
            (nkept,), summing to one as far as the moments are matched.
        diagnostics : CompressionDiagnostics
            The moment residual and the kept points' indices.

        Raises
        ------
        TypeError
            If ``basis`` does not satisfy :class:`CompressionBasisProtocol`.
        ValueError
            If ``points`` is not 2D or ``weights`` is not (nsamples,).
        """
        if not isinstance(basis, CompressionBasisProtocol):
            raise TypeError(
                "basis must satisfy CompressionBasisProtocol, got "
                f"{type(basis).__name__}"
            )
        if points.ndim != 2:
            raise ValueError(
                f"points must have shape (nvars, n), got {tuple(points.shape)}"
            )
        if weights.shape != (points.shape[1],):
            raise ValueError(
                f"weights must have shape ({points.shape[1]},), "
                f"got {tuple(weights.shape)}"
            )
        bkd = self._bkd
        values = self._values(basis, points)
        moments = values.T @ weights
        candidates = self._selector.select(values)
        result = self._solver.solve(values[candidates].T, moments)
        keep = bkd.where(result.weights > 0.0)[0]
        indices = candidates[keep]
        diagnostics = CompressionDiagnostics(
            result.relative_residual, int(values.shape[1]), indices
        )
        return (points[:, indices], result.weights[keep]), diagnostics

    def __repr__(self) -> str:
        return f"{type(self).__name__}(selector={self._selector!r})"
