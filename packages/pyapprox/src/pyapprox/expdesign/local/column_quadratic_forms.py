r"""The quadratic forms of the columns of a design state.

With the state :math:`u = \mathrm{vec}(X)` of
:class:`~pyapprox.expdesign.local.design_residual.DesignResidual`, the
columns :math:`x_j` of the ``(n, m)`` matrix :math:`X` one after another,
the term

.. math::

    Q_j(u;\, w) = x_j^\top M_0(w)\, x_j, \qquad
    M_0(w) = \sum_k w_k M_{0,k}, \qquad j = 0, \dots, m - 1,

has ``m`` entries. With :math:`X = M_1(w)^{-1}` their sum is the
A-optimal criterion :math:`\mathrm{tr}(M_1^{-1} M_0 M_1^{-1})` (for
symmetric :math:`M_1`); with a single column :math:`X = M_1^{-1} c` it is
the C-optimal one.

Its derivatives, with :math:`S(v) = M_0(v) + M_0(v)^\top` and the value
weights :math:`\omega`, are all actions:

- :math:`\partial Q_j/\partial u\; \delta u = \delta x_j^\top S(w)\, x_j`;
- :math:`\partial Q_j/\partial w\; v = x_j^\top M_0(v)\, x_j`;
- :math:`(\omega^\top Q)_{uu}\, \delta u = \mathrm{vec}_j(\omega_j S(w)\,
  \delta x_j)`;
- :math:`(\omega^\top Q)_{uw}\, v = \mathrm{vec}_j(\omega_j S(v)\, x_j)`
  and its transpose :math:`(\omega^\top Q)_{wu}\, \delta u = (\sum_j
  \omega_j\, \delta x_j^\top S_k\, x_j)_k`;
- :math:`(\omega^\top Q)_{ww} = 0`: :math:`Q` is linear in :math:`w`.
"""

from typing import Generic, Optional, Protocol, runtime_checkable

from pyapprox.implicitfunction.functional_terms import StateTermDerivatives
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class ColumnFormWeightsProtocol(Protocol[Array]):
    """The weights :class:`ColumnQuadraticForms` reads."""

    def bkd(self) -> Backend[Array]: ...

    def nparams(self) -> int: ...

    def weights(self) -> Array: ...


class _StateLinearization(Generic[Array]):
    r""":math:`\delta u \mapsto (\delta x_j^\top S x_j)_j`; transposed,
    :math:`\omega \mapsto \mathrm{vec}_j(\omega_j S x_j)`, with the columns
    :math:`S x_j` held as the rows of an ``(m, n)`` array."""

    def __init__(self, products: Array, bkd: Backend[Array]) -> None:
        self._products, self._bkd = products, bkd

    def apply(self, x: Array) -> Array:
        bkd = self._bkd
        nrhs, n = self._products.shape[0], self._products.shape[1]
        blockwise = bkd.reshape(x, (nrhs, n, x.shape[1]))
        return bkd.einsum("ja,jac->jc", self._products, blockwise)

    def apply_transpose(self, weights: Array) -> Array:
        bkd = self._bkd
        nrhs, n = self._products.shape[0], self._products.shape[1]
        product = bkd.einsum("ja,jc->jac", self._products, weights)
        return bkd.reshape(product, (nrhs * n, weights.shape[1]))


class _ParamLinearization(Generic[Array]):
    r""":math:`v \mapsto (x_j^\top M_0(v)\, x_j)_j`; transposed,
    :math:`\omega \mapsto (\sum_j \omega_j x_j^\top M_{0,k} x_j)_k`."""

    def __init__(self, matrices: Array, columns: Array, bkd: Backend[Array]) -> None:
        self._matrices, self._columns, self._bkd = matrices, columns, bkd

    def apply(self, x: Array) -> Array:
        bkd = self._bkd
        weighted = bkd.einsum("kc,kab->cab", x, self._matrices)
        product = bkd.einsum("cab,jb->cja", weighted, self._columns)
        return bkd.einsum("ja,cja->jc", self._columns, product)

    def apply_transpose(self, weights: Array) -> Array:
        bkd = self._bkd
        # G_c = sum_j omega_jc x_j x_j^T, then <M0_k, G_c> for every k.
        scaled = bkd.einsum("jc,ja->cja", weights, self._columns)
        outer = bkd.einsum("cja,jb->cab", scaled, self._columns)
        return bkd.einsum("kab,cab->kc", self._matrices, outer)


class ColumnQuadraticForms(Generic[Array]):
    r""":math:`Q_j(u;\, w) = x_j^\top M_0(w)\, x_j` for each column
    :math:`x_j` of the ``(n, m)`` matrix of :math:`u = \mathrm{vec}(X)`.

    Satisfies :class:`~pyapprox.implicitfunction.functional_terms.
    StateTermProtocol` with states as backend columns of size ``n m``,
    values of ``m`` entries and a second-order bundle. Every field reads
    the current weights when called. The derivatives are analytic: the
    weights are not differentiated through.

    Parameters
    ----------
    weights : ColumnFormWeightsProtocol
        The weights :math:`w`, e.g.
        :class:`~pyapprox.expdesign.local.design_residual.DesignWeights`,
        the same object the state equation reads; the backend is read from
        it.
    design_matrices : Array
        The per-point matrices :math:`M_{0,k}`. Shape: ``(nweights, n, n)``
    nrhs : int
        The number of columns ``m`` of :math:`X`.

    Raises
    ------
    TypeError
        If ``weights`` does not satisfy :class:`ColumnFormWeightsProtocol`.
    ValueError
        If ``design_matrices`` is not ``(nweights, n, n)`` or ``nrhs`` is
        not positive.
    """

    def __init__(
        self,
        weights: ColumnFormWeightsProtocol[Array],
        design_matrices: Array,
        nrhs: int,
    ) -> None:
        if not isinstance(weights, ColumnFormWeightsProtocol):
            raise TypeError(
                "weights must satisfy ColumnFormWeightsProtocol, got "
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
        if nrhs < 1:
            raise ValueError(f"nrhs must be positive, got {nrhs}")
        bkd = weights.bkd()
        self._weights, self._bkd = weights, bkd
        self._matrices = design_matrices
        # S_k = M0_k + M0_k^T: the derivative of x^T M0_k x in x.
        self._symmetrized = design_matrices + bkd.transpose(design_matrices, (0, 2, 1))
        self._n, self._nrhs = int(design_matrices.shape[1]), nrhs
        self._derivatives: StateTermDerivatives[Array, Array] = (
            StateTermDerivatives.second_order(
                self._wrt_state,
                self._wrt_param,
                self._state_state,
                self._state_param,
                self._param_state,
                self._param_param,
            )
        )

    def nqoi(self) -> int:
        """The number of columns ``m``."""
        return self._nrhs

    def value(self, state: Array) -> Array:
        r""":math:`(x_j^\top M_0(w)\, x_j)_j`. Shape: ``(m, 1)``"""
        columns = self._columns(state)
        product = self._bkd.einsum("ab,jb->ja", self._weighted(), columns)
        forms = self._bkd.einsum("ja,ja->j", columns, product)
        return self._bkd.reshape(forms, (self._nrhs, 1))

    def derivatives(self) -> StateTermDerivatives[Array, Array]:
        return self._derivatives

    def _columns(self, state: Array) -> Array:
        """The columns of :math:`X` as the rows of an ``(m, n)`` array."""
        size = self._n * self._nrhs
        if tuple(state.shape) != (size, 1):
            raise ValueError(
                f"state must have shape ({size}, 1), got {tuple(state.shape)}"
            )
        return self._bkd.reshape(state, (self._nrhs, self._n))

    def _weighted(self) -> Array:
        """:math:`M_0(w)` at the current weights."""
        return self._bkd.einsum(
            "k,kab->ab", self._weights.weights()[:, 0], self._matrices
        )

    def _symmetrized_at(self, v: Array) -> Array:
        """:math:`S(v)` for a weight column ``v``."""
        return self._bkd.einsum("k,kab->ab", v[:, 0], self._symmetrized)

    def _products(self, matrix: Array, state: Array) -> Array:
        """The columns :math:`B x_j` as the rows of an ``(m, n)`` array."""
        return self._bkd.einsum("ab,jb->ja", matrix, self._columns(state))

    def _wrt_state(self, state: Array) -> _StateLinearization[Array]:
        weights = self._weights.weights()
        return _StateLinearization(
            self._products(self._symmetrized_at(weights), state), self._bkd
        )

    def _wrt_param(self, state: Array) -> _ParamLinearization[Array]:
        return _ParamLinearization(self._matrices, self._columns(state), self._bkd)

    def _scaled_vec(self, weights: Array, products: Array) -> Array:
        r""":math:`\mathrm{vec}_j(\omega_j p_j)` for rows :math:`p_j`."""
        scaled = weights[:, 0:1] * products
        return self._bkd.reshape(scaled, (self._nrhs * self._n, 1))

    def _state_state(self, state: Array, weights: Array, x: Array) -> Array:
        symmetrized = self._symmetrized_at(self._weights.weights())
        return self._scaled_vec(weights, self._products(symmetrized, x))

    def _state_param(self, state: Array, weights: Array, x: Array) -> Array:
        return self._scaled_vec(weights, self._products(self._symmetrized_at(x), state))

    def _param_state(self, state: Array, weights: Array, x: Array) -> Array:
        bkd = self._bkd
        scaled = weights[:, 0:1] * self._columns(x)
        entries = bkd.einsum(
            "ja,kab,jb->k", scaled, self._symmetrized, self._columns(state)
        )
        return bkd.reshape(entries, (self._matrices.shape[0], 1))

    def _param_param(self, state: Array, weights: Array, x: Array) -> Optional[Array]:
        return None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(nweights={self._matrices.shape[0]}, "
            f"n={self._n}, m={self._nrhs})"
        )
