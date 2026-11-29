r"""The design state equation of local optimal experimental design.

The criteria of local OED are functions of :math:`X = M_1(w)^{-1} C`,
where :math:`M_1(w) = \sum_k w_k M_{1,k}` is the weighted sum of the
per-point design matrices :math:`M_{1,k}` (``(n, n)`` each), :math:`w`
the design weights and :math:`C` a fixed ``(n, m)`` right-hand side
(:math:`C = I` for A- and I-optimality, a single column for
C-optimality). :math:`X` is the solution of the residual

.. math::

    R(u;\, w) = (I_m \otimes M_1(w))\, u - \mathrm{vec}(C) = 0,

with the state :math:`u = \mathrm{vec}(X)`, the columns of :math:`X` one
after another (``u[j n + i] = X[i, j]``). :class:`DesignResidual` is that
residual, an implicit-function residual
(:class:`~pyapprox.implicitfunction.residual.ResidualProtocol`) whose
state Jacobian :math:`I_m \otimes M_1(w)` is constant in :math:`u` and
block-diagonal (``m`` copies of :math:`M_1(w)`), so
:class:`~pyapprox.linalg.backend_block_diagonal.BlockDiagonalLU` factors
it once per weights. :class:`DesignWeights` holds the weights it reads
and the version that moves on every change.

Every derivative is an action, never an assembled matrix:

- :math:`R_w v = (I_m \otimes M_1(v))\, u`, i.e.
  :math:`\mathrm{vec}(M_1(v) X)`;
- :math:`\lambda^\top R_{uw}`: :math:`v \mapsto (I_m \otimes M_1(v))^\top
  \lambda`, i.e. :math:`\mathrm{vec}(M_1(v)^\top \Lambda)`;
- :math:`R_{uu} = 0` (:math:`R` is affine in :math:`u`) and
  :math:`R_{ww} = 0` (:math:`R` is affine in :math:`w`), stated as zero.

:math:`R + \mathrm{vec}(C)` is bilinear in :math:`(u, w)`, so for any
scalars :math:`a, b`

.. math::

    R(a u_1 + b u_2;\, w) &= a R(u_1;\, w) + b R(u_2;\, w)
        + (a + b - 1)\, \mathrm{vec}(C), \\
    R(u;\, a w_1 + b w_2) &= a R(u;\, w_1) + b R(u;\, w_2)
        + (a + b - 1)\, \mathrm{vec}(C).
"""

from typing import Generic, Optional, Protocol, runtime_checkable

from pyapprox.implicitfunction.residual_derivatives import (
    STATED_ZERO,
    DerivativeOperator,
    ResidualDerivatives,
    ResidualJacobian,
)
from pyapprox.linalg.backend_block_diagonal import (
    BackendBlockDiagonalOperator,
    BlockDiagonalFormat,
)
from pyapprox.linalg.backend_dense import BackendVectorSpace, backend_dtype_name
from pyapprox.linalg.operators import (
    LinearizationPoint,
    LinearizedOperator,
    MatrixFree,
    OperatorProperties,
    SpaceDescriptor,
)
from pyapprox.util.backends.protocols import Array, Backend


class DesignWeights(Generic[Array]):
    """The design weights :math:`w`, and how often they were set.

    Satisfies the parameter-setter protocol of the steady implicit-function
    engine (``nparams``, ``set_param``); what reads the weights reads them
    from here, so one ``set_param`` moves every reader, and the version
    tells a reader whether work it did at earlier weights is still
    current.

    Parameters
    ----------
    bkd : Backend
        The backend of the weights.
    nweights : int
        The number of candidate design points.

    Raises
    ------
    ValueError
        If ``nweights`` is not positive.
    """

    def __init__(self, bkd: Backend[Array], nweights: int) -> None:
        if nweights < 1:
            raise ValueError(f"nweights must be positive, got {nweights}")
        self._bkd = bkd
        self._nweights = nweights
        self._weights: Optional[Array] = None
        self._version = 0

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nparams(self) -> int:
        """The number of weights."""
        return self._nweights

    def set_param(self, param: Array) -> None:
        """Set the weights and move the version.

        Parameters
        ----------
        param : Array
            The weights. Shape: ``(nweights,)``

        Raises
        ------
        ValueError
            If ``param`` does not have shape ``(nweights,)``.
        """
        if tuple(param.shape) != (self._nweights,):
            raise ValueError(
                f"param must have shape ({self._nweights},), got {tuple(param.shape)}"
            )
        self._weights = self._bkd.reshape(param, (self._nweights, 1))
        self._version += 1

    def weights(self) -> Array:
        """The weights last set. Shape: ``(nweights, 1)``

        Raises
        ------
        RuntimeError
            If ``set_param`` has not been called.
        """
        if self._weights is None:
            raise RuntimeError("set_param() must be called before the weights are read")
        return self._weights

    def parameters_version(self) -> int:
        """The number of ``set_param`` calls so far."""
        return self._version

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(nweights={self._nweights}, version={self._version})"
        )


@runtime_checkable
class DesignWeightsSourceProtocol(Protocol[Array]):
    """The weights :class:`DesignResidual` reads, and their version."""

    def bkd(self) -> Backend[Array]: ...

    def nparams(self) -> int: ...

    def weights(self) -> Array: ...

    def parameters_version(self) -> int: ...


class _WeightedBlockProducts(Generic[Array]):
    r"""Weights to states, :math:`v \mapsto \mathrm{vec}(\sum_k v_k A_k Z)`
    for a stack of ``(n, n)`` matrices :math:`A_k` and a fixed ``(n, m)``
    :math:`Z`, held by its columns as ``(m, n)``; matrix-free.

    The transpose is :math:`y \mapsto (\mathrm{tr}(Z^\top A_k^\top
    Y))_k` with :math:`Y` the ``(n, m)`` matrix of ``y``.
    """

    def __init__(
        self,
        blocks: Array,
        columns: Array,
        params: SpaceDescriptor,
        states: SpaceDescriptor,
        bkd: Backend[Array],
    ) -> None:
        self._blocks, self._columns = blocks, columns
        self._params, self._states = params, states
        self._bkd = bkd

    def domain(self) -> SpaceDescriptor:
        return self._params

    def range(self) -> SpaceDescriptor:
        return self._states

    def properties(self) -> OperatorProperties:
        return OperatorProperties()

    def format(self) -> MatrixFree:
        return MatrixFree()

    def apply(self, x: Array, out: Optional[Array] = None) -> Array:
        bkd = self._bkd
        if x.ndim != 2 or x.shape[0] != self._params.size:
            raise ValueError(
                f"input must have shape ({self._params.size}, ncols), "
                f"got {tuple(x.shape)}"
            )
        # One weighted matrix per column of x, then its product with Z.
        weighted = bkd.einsum("kc,kij->cij", x, self._blocks)
        product = bkd.einsum("cij,mj->mic", weighted, self._columns)
        return bkd.reshape(product, (self._states.size, x.shape[1]))

    def apply_transpose(self, y: Array, out: Optional[Array] = None) -> Array:
        bkd = self._bkd
        if y.ndim != 2 or y.shape[0] != self._states.size:
            raise ValueError(
                f"input must have shape ({self._states.size}, ncols), "
                f"got {tuple(y.shape)}"
            )
        nrhs, n = self._columns.shape[0], self._columns.shape[1]
        blockwise = bkd.reshape(y, (nrhs, n, y.shape[1]))
        # G_c = Y_c Z^T, then <A_k, G_c> for every k.
        outer = bkd.einsum("mic,mj->cij", blockwise, self._columns)
        return bkd.einsum("kij,cij->kc", self._blocks, outer)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(nblocks={self._blocks.shape[0]})"


class DesignResidual(Generic[Array]):
    r""":math:`R(u;\, w) = (I_m \otimes M_1(w))\, u - \mathrm{vec}(C)`, with
    :math:`M_1(w) = \sum_k w_k M_{1,k}`.

    Satisfies
    :class:`~pyapprox.implicitfunction.residual.ResidualProtocol` with
    states as backend columns of size ``n m`` and a Jacobian in
    :class:`~pyapprox.linalg.backend_block_diagonal.BlockDiagonalFormat`.
    Its bundle is second order: the constant Jacobian
    :math:`I_m \otimes M_1(w)`, the parameter Jacobian and the
    state-parameter second derivative as actions (both transposable), and
    the state-state and parameter-parameter second derivatives stated
    zero. Every field reads the current weights when called.

    The weights are not differentiated through: the derivatives are
    analytic.

    Parameters
    ----------
    weights : DesignWeightsSourceProtocol
        The weights :math:`w` and their version, e.g.
        :class:`DesignWeights`; the backend is read from it.
    design_matrices : Array
        The per-point matrices :math:`M_{1,k}`. Shape:
        ``(nweights, n, n)``
    rhs : Array
        :math:`C`. Shape: ``(n, m)``

    Raises
    ------
    TypeError
        If ``weights`` does not satisfy
        :class:`DesignWeightsSourceProtocol`.
    ValueError
        If ``design_matrices`` is not ``(nweights, n, n)`` or ``rhs`` is
        not ``(n, m)`` with ``m >= 1``.
    """

    def __init__(
        self,
        weights: DesignWeightsSourceProtocol[Array],
        design_matrices: Array,
        rhs: Array,
    ) -> None:
        if not isinstance(weights, DesignWeightsSourceProtocol):
            raise TypeError(
                "weights must satisfy DesignWeightsSourceProtocol, got "
                f"{type(weights).__name__}"
            )
        nweights = weights.nparams()
        if (
            design_matrices.ndim != 3
            or design_matrices.shape[0] != nweights
            or design_matrices.shape[1] != design_matrices.shape[2]
        ):
            raise ValueError(
                f"design_matrices must have shape ({nweights}, n, n), got "
                f"{tuple(design_matrices.shape)}"
            )
        n = int(design_matrices.shape[1])
        if rhs.ndim != 2 or rhs.shape[0] != n or rhs.shape[1] < 1:
            raise ValueError(
                f"rhs must have shape ({n}, m) with m >= 1, got {tuple(rhs.shape)}"
            )
        bkd = weights.bkd()
        self._weights, self._bkd = weights, bkd
        self._matrices = design_matrices
        self._transposed = bkd.transpose(design_matrices, (0, 2, 1))
        self._n, self._nrhs = n, int(rhs.shape[1])
        dtype = backend_dtype_name(bkd)
        self._state_descriptor = SpaceDescriptor("state", n * self._nrhs, dtype)
        self._param_descriptor = SpaceDescriptor("param", nweights, dtype)
        self._states = BackendVectorSpace(self._state_descriptor, bkd)
        self._params = BackendVectorSpace(self._param_descriptor, bkd)
        self._vec_rhs = self.state_from_matrix(rhs)
        self._bundle: ResidualDerivatives[Array, BlockDiagonalFormat[Array]] = (
            ResidualDerivatives.second_order(
                self._states,
                self._params,
                ResidualJacobian.constant(self._jacobian),
                self._param,
                state_state=STATED_ZERO,
                state_param=self._state_param,
                param_param=STATED_ZERO,
            )
        )

    def space(self) -> BackendVectorSpace[Array]:
        """The state space: ``n m`` entries, column after column of
        :math:`X`."""
        return self._states

    def param_space(self) -> BackendVectorSpace[Array]:
        """The weight space: ``nweights`` entries."""
        return self._params

    def nrhs(self) -> int:
        """The number of columns ``m`` of :math:`C`."""
        return self._nrhs

    def state_matrix(self, state: Array) -> Array:
        r"""The ``(n, m)`` matrix :math:`X` of a state
        :math:`\mathrm{vec}(X)`, shape ``(n m, 1)``."""
        self._check_state(state)
        return self._bkd.transpose(self._columns(state))

    def state_from_matrix(self, matrix: Array) -> Array:
        r""":math:`\mathrm{vec}(X)`, shape ``(n m, 1)``, of an ``(n, m)``
        matrix :math:`X`."""
        if tuple(matrix.shape) != (self._n, self._nrhs):
            raise ValueError(
                f"matrix must have shape ({self._n}, {self._nrhs}), got "
                f"{tuple(matrix.shape)}"
            )
        bkd = self._bkd
        return bkd.reshape(bkd.transpose(matrix), (self._n * self._nrhs, 1))

    def information_matrix(self) -> Array:
        r""":math:`M_1(w)` at the current weights. Shape: ``(n, n)``"""
        return self._bkd.einsum(
            "k,kij->ij", self._weights.weights()[:, 0], self._matrices
        )

    def __call__(self, state: Array) -> Array:
        """:math:`R` at ``state``. Shape: ``(n m, 1)``"""
        self._check_state(state)
        bkd = self._bkd
        product = bkd.einsum(
            "ij,mj->mi", self.information_matrix(), self._columns(state)
        )
        return bkd.reshape(product, (self._n * self._nrhs, 1)) - self._vec_rhs

    def derivatives(self) -> ResidualDerivatives[Array, BlockDiagonalFormat[Array]]:
        return self._bundle

    def parameters_version(self) -> int:
        """The weights' version."""
        return self._weights.parameters_version()

    def _check_state(self, state: Array) -> None:
        size = self._state_descriptor.size
        if tuple(state.shape) != (size, 1):
            raise ValueError(
                f"state must have shape ({size}, 1), got {tuple(state.shape)}"
            )

    def _columns(self, state: Array) -> Array:
        """The columns of :math:`X` as the rows of an ``(m, n)`` array."""
        return self._bkd.reshape(state, (self._nrhs, self._n))

    def _jacobian(
        self, point: LinearizationPoint
    ) -> LinearizedOperator[Array, BlockDiagonalFormat[Array]]:
        bkd = self._bkd
        blocks = bkd.stack([self.information_matrix()] * self._nrhs)
        op = BackendBlockDiagonalOperator(blocks, self._state_descriptor, bkd)
        return LinearizedOperator(op, point)

    def _param(self, state: Array) -> DerivativeOperator[Array]:
        self._check_state(state)
        return _WeightedBlockProducts(
            self._matrices,
            self._columns(state),
            self._param_descriptor,
            self._state_descriptor,
            self._bkd,
        )

    def _state_param(self, state: Array, adj: Array) -> DerivativeOperator[Array]:
        self._check_state(adj)
        return _WeightedBlockProducts(
            self._transposed,
            self._columns(adj),
            self._param_descriptor,
            self._state_descriptor,
            self._bkd,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(nweights={self._param_descriptor.size}, "
            f"n={self._n}, m={self._nrhs})"
        )
