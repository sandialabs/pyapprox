"""Time-evolving vector field for flow matching.

At each training time t_k, an orthonormal polynomial basis is built from
the marginal distribution of x_t via the Stieltjes/Lanczos algorithm.

Two coefficient strategies are supported:

- **Kronecker** (default when ``per_slice=False``): Global Legendre time
  expansion ``v(x, t) = sum_{n,j} c_{nj} phi_n^t(x) psi_j(t)``, fitted
  by ``fitters.least_squares.LeastSquaresFitter`` through
  ``basis_matrix`` and ``set_coefficients``.
- **Per-slice** (default when ``per_slice=True``): independent
  coefficients at each training t_k, fitted by
  ``fitters.least_squares.PerSliceLeastSquaresFitter`` through
  ``slice_basis_matrix`` and ``set_slice_coefficients``. Evaluation is
  valid only at the training t_k.

The vector field does not fit itself.
"""

from typing import Generic, Optional, Protocol, Sequence, Union, runtime_checkable

from pyapprox.generative.flowmatching.basis_factory import (
    StieltjesBasisFactory,
)
from pyapprox.generative.flowmatching.basis_interp import (
    IdentityInterpolator,
)
from pyapprox.generative.flowmatching.basis_state import (
    StieltjesBasisState,
)
from pyapprox.generative.flowmatching.protocols import (
    ProbabilityPathProtocol,
)
from pyapprox.generative.flowmatching.quad_data import (
    FlowMatchingQuadData,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transformed import TransformedBasis1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameter,
    HyperParameterList,
)

BasisInterpolator = IdentityInterpolator[Array]


class _TimeBasisProtocol(Protocol, Generic[Array]):
    """The Legendre time basis, as the Kronecker strategy evaluates it."""

    def __call__(self, samples: Array) -> Array:
        """Evaluate at samples of shape (1, n); returns (n, nterms)."""
        ...


def _make_legendre_basis(
    n_legendre: int, bkd: Backend[Array]
) -> _TimeBasisProtocol[Array]:
    """Create orthonormal Legendre basis on [0, 1] with n_legendre terms."""
    basis = TransformedBasis1D(
        LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
    )
    basis.set_nterms(n_legendre)
    return basis


def _scatter_slices(
    blocks: Sequence[Array], index_blocks: Sequence[Array], bkd: Backend[Array]
) -> Array:
    """Join per-slice row blocks back into the original sample order.

    ``blocks[k]`` holds the rows for samples ``index_blocks[k]``; together
    the index blocks partition ``range(n)``.
    """
    rows = bkd.concatenate(list(blocks), axis=0)
    order = bkd.argsort(bkd.concatenate(list(index_blocks), axis=0))
    return rows[order]


# ------------------------------------------------------------------ #
#  Coefficient strategy protocol and implementations                  #
# ------------------------------------------------------------------ #


@runtime_checkable
class CoefficientStrategy(Protocol[Array]):
    """Protocol for coefficient evaluation strategies."""

    def evaluate(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array: ...

    def evaluate_deriv(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array: ...


class PerSliceStrategy(Generic[Array]):
    """Independent coefficients at each training t_k.

    Evaluation is only valid at the exact training time nodes. The
    coefficients are set by a fitter through ``set_slice_coefficients``.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._slice_coefs: Optional[list[Array]] = None
        self._t_nodes: Optional[Array] = None
        self._n_basis: int = 0
        self._nqoi: int = 0

    def set_slice_coefficients(self, t_nodes: Array, coefs: Sequence[Array]) -> None:
        """Set one coefficient block per time node.

        Parameters
        ----------
        t_nodes : Array
            Time nodes, shape ``(n_t,)``.
        coefs : Sequence[Array]
            ``coefs[k]`` has shape ``(n_basis, nqoi)`` for ``t_nodes[k]``.

        Raises
        ------
        ValueError
            If the counts differ or no blocks are given.
        """
        if len(coefs) == 0 or t_nodes.shape[0] != len(coefs):
            raise ValueError(
                f"need one coefficient block per time node, got "
                f"{len(coefs)} blocks for {t_nodes.shape[0]} nodes"
            )
        self._t_nodes = t_nodes
        self._slice_coefs = list(coefs)
        self._n_basis = coefs[0].shape[0]
        self._nqoi = coefs[0].shape[1]

    def _require_fitted(self) -> tuple[Array, list[Array]]:
        if self._t_nodes is None or self._slice_coefs is None:
            raise RuntimeError(
                "PerSliceStrategy has no coefficients; fit it with "
                "PerSliceLeastSquaresFitter first"
            )
        return self._t_nodes, self._slice_coefs

    def _get_coefs(self, t_val: float, bkd: Backend[Array]) -> Array:
        """Get coefficients at t_val via exact snapshot lookup.

        Raises ValueError if t_val does not match any training node.
        """
        t_nodes, slice_coefs = self._require_fitted()

        diffs = bkd.abs(t_nodes - t_val)
        idx = int(bkd.to_float(bkd.argmin(diffs)))
        if bkd.to_float(diffs[idx]) < 1e-12:
            return slice_coefs[idx]

        raise ValueError(
            f"PerSliceStrategy: t={t_val} does not match any training "
            f"snapshot (nearest is {bkd.to_float(t_nodes[idx])}, "
            f"gap={bkd.to_float(diffs[idx]):.2e}). "
            f"Evaluation is only valid at training time nodes."
        )

    def evaluate(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array:
        """v(x, t) = phi(x) @ c(t), returns (nqoi, n_k)."""
        phi = state.eval(x_row)
        c = self._get_coefs(t_val, bkd)
        return (phi @ c).T

    def evaluate_deriv(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array:
        """dv/dx at (x, t), returns (n_k, nqoi)."""
        dphi = state.eval_derivatives(x_row, order=1)
        c = self._get_coefs(t_val, bkd)
        return dphi @ c

    def get_slice_coefs(self) -> list[Array]:
        """Return per-slice coefficient list."""
        return self._require_fitted()[1]

    def n_basis(self) -> int:
        return self._n_basis

    def nqoi(self) -> int:
        return self._nqoi


class KroneckerStrategy(Generic[Array]):
    """Global Kronecker product fitting with Legendre time expansion.

    Fits ``v(x, t) = sum_{n,j} c_{nj} phi_n^t(x) psi_j(t)`` via a
    single global least squares solve.
    """

    def __init__(self, bkd: Backend[Array], n_legendre: int = 1) -> None:
        self._bkd = bkd
        self._n_legendre = n_legendre
        self._legendre = _make_legendre_basis(n_legendre, bkd)
        self._coef: Optional[Array] = None
        self._n_basis: int = 0
        self._n_total: int = 0
        self._initialized: bool = False

    def _eval_legendre(self, t_vals: Array) -> Array:
        t_2d = self._bkd.reshape(t_vals, (1, -1))
        return self._legendre(t_2d)

    def _kronecker_block(self, phi: Array, psi: Array, n_k: int) -> Array:
        bkd = self._bkd
        return bkd.reshape(
            bkd.reshape(phi, (n_k, self._n_basis, 1))
            * bkd.reshape(psi, (n_k, 1, self._n_legendre)),
            (n_k, self._n_total),
        )

    def basis_matrix(
        self,
        interpolator: BasisInterpolator[Array],
        vf_input: Array,
        bkd: Backend[Array],
    ) -> Array:
        """Compute the Kronecker basis matrix."""
        t_row = vf_input[0, :]
        x_row = vf_input[1:2, :]
        n_quad = vf_input.shape[1]

        # Fast path: single t
        if bkd.to_float(bkd.max(bkd.abs(t_row - t_row[0]))) < 1e-12:
            t_val = bkd.to_float(t_row[0])
            state = interpolator(t_val)
            phi = state.eval(x_row)
            psi = self._eval_legendre(t_row)
            return self._kronecker_block(phi, psi, n_quad)

        unique_t = bkd.unique(t_row)
        blocks: list[Array] = []
        index_blocks: list[Array] = []

        for ii in range(unique_t.shape[0]):
            t_val = bkd.to_float(unique_t[ii])
            mask = bkd.abs(t_row - unique_t[ii]) < 1e-12
            indices = bkd.where(mask)[0]
            n_k = indices.shape[0]

            state = interpolator(t_val)
            phi_slice = state.eval(x_row[:, indices])
            psi_slice = self._eval_legendre(t_row[indices])
            blocks.append(self._kronecker_block(phi_slice, psi_slice, n_k))
            index_blocks.append(indices)

        return _scatter_slices(blocks, index_blocks, bkd)

    def evaluate(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array:
        """v(x, t) = (phi kron psi) @ c, returns (nqoi, n_k)."""
        coef = self.get_coefficients()
        n_k = x_row.shape[1]
        phi = state.eval(x_row)
        t_arr = bkd.full((n_k,), t_val)
        psi = self._eval_legendre(t_arr)
        basis = self._kronecker_block(phi, psi, n_k)
        return (basis @ coef).T

    def evaluate_deriv(
        self,
        t_val: float,
        state: StieltjesBasisState[Array],
        x_row: Array,
        bkd: Backend[Array],
    ) -> Array:
        """dv/dx, returns (n_k, nqoi)."""
        coef = self.get_coefficients()
        n_k = x_row.shape[1]
        dphi = state.eval_derivatives(x_row, order=1)
        t_arr = bkd.full((n_k,), t_val)
        psi = self._eval_legendre(t_arr)
        dbasis_dx = self._kronecker_block(dphi, psi, n_k)
        return dbasis_dx @ coef

    def get_coefficients(self) -> Array:
        if self._coef is None:
            return self._bkd.zeros((self._n_total, 1))
        return self._coef

    def set_coefficients(self, coef: Array) -> None:
        self._coef = coef

    def set_n_basis(self, n_basis: int, nqoi: int = 1) -> None:
        """Set spatial basis count (called during VF construction)."""
        self._n_basis = n_basis
        self._n_total = n_basis * self._n_legendre
        if self._coef is None:
            self._coef = self._bkd.zeros((self._n_total, nqoi))

    def n_legendre(self) -> int:
        return self._n_legendre


CoefficientStrategyType = Union[PerSliceStrategy[Array], KroneckerStrategy[Array]]


class StieltjesFlowVF(Generic[Array]):
    """Vector field with time-evolving 1D Stieltjes polynomial basis.

    Delegates coefficient fitting and evaluation to a ``CoefficientStrategy``:
    either ``PerSliceStrategy`` (independent fit per t_k) or
    ``KroneckerStrategy`` (global Legendre time expansion).

    Parameters
    ----------
    interpolator : IdentityInterpolator
        Maps t values to ``StieltjesBasisState`` objects.
    strategy : PerSliceStrategy or KroneckerStrategy
        Coefficient fitting strategy.
    nqoi : int
        Number of output dimensions.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        interpolator: BasisInterpolator[Array],
        strategy: CoefficientStrategyType[Array],
        nqoi: int,
        bkd: Backend[Array],
    ) -> None:
        self._interp = interpolator
        self._strategy = strategy
        self._nqoi = nqoi
        self._bkd = bkd
        self._n_basis = interpolator.states()[0].n_basis()

        # For backward compat: track n_total and coef for Kronecker
        if isinstance(strategy, KroneckerStrategy):
            strategy.set_n_basis(self._n_basis, nqoi)
            self._n_total = self._n_basis * strategy.n_legendre()
        else:
            self._n_total = self._n_basis

        self._coef: Array = bkd.zeros((self._n_total, nqoi))
        self._hyp_list: Optional[HyperParameterList[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Input dimensionality (t, x)."""
        return 2

    def nterms(self) -> int:
        """Number of basis terms."""
        return self._n_total

    def n_basis(self) -> int:
        """Number of Stieltjes spatial basis terms."""
        return self._n_basis

    def n_legendre(self) -> int:
        """Number of Legendre time basis terms."""
        if isinstance(self._strategy, KroneckerStrategy):
            return self._strategy.n_legendre()
        return 1

    def nqoi(self) -> int:
        """Number of output dimensions."""
        return self._nqoi

    def get_coefficients(self) -> Array:
        """Return coefficients.

        For KroneckerStrategy: shape ``(n_total, nqoi)``.
        For PerSliceStrategy: returns the first slice's coefficients
        (use ``strategy.get_slice_coefs()`` for all slices).
        """
        if isinstance(self._strategy, KroneckerStrategy):
            return self._strategy.get_coefficients()
        return self._coef

    def set_coefficients(self, coef: Array) -> None:
        """Set coefficients.

        Parameters
        ----------
        coef : Array
            Shape ``(n_total, nqoi)`` or ``(n_total,)`` for nqoi=1.
        """
        if coef.ndim == 1:
            coef = self._bkd.reshape(coef, (-1, 1))
        if isinstance(self._strategy, KroneckerStrategy):
            if coef.shape != (self._n_total, self._nqoi):
                raise ValueError(
                    f"Expected shape ({self._n_total}, {self._nqoi}), got {coef.shape}"
                )
            self._strategy.set_coefficients(coef)
        self._coef = coef
        if self._hyp_list is not None:
            self._hyp_list.set_values(self._bkd.flatten(coef))

    def hyp_list(self) -> HyperParameterList[Array]:
        """Return hyperparameter list for coefficient optimization.

        Only meaningful for KroneckerStrategy.
        """
        if isinstance(self._strategy, PerSliceStrategy):
            raise NotImplementedError(
                "hyp_list() is not supported for PerSliceStrategy. "
                "Use KroneckerStrategy for optimizer-based fitting."
            )
        if self._hyp_list is None:
            ncoeffs = self._n_total * self._nqoi
            self._hyp_list = HyperParameterList(
                [
                    HyperParameter(
                        name="coefficients",
                        nparams=ncoeffs,
                        values=self._bkd.flatten(self._coef),
                        bounds=(-1e10, 1e10),
                        bkd=self._bkd,
                    )
                ],
                self._bkd,
            )
        return self._hyp_list

    def sync_params(self) -> None:
        """Sync coefficients from hyp_list values."""
        if self._hyp_list is not None:
            values = self._hyp_list.get_values()
            self._coef = self._bkd.reshape(values, (self._n_total, self._nqoi))
            if isinstance(self._strategy, KroneckerStrategy):
                self._strategy.set_coefficients(self._coef)

    def _get_state(self, t_val: float) -> StieltjesBasisState[Array]:
        """Evaluate basis state at a given t value."""
        return self._interp(t_val)

    def basis_matrix(self, vf_input: Array) -> Array:
        """Compute basis matrix for input ``[t; x]``.

        Only supported for KroneckerStrategy.

        Parameters
        ----------
        vf_input : Array
            Shape ``(2, n_quad)`` with row 0 = t, row 1 = x.

        Returns
        -------
        Array
            Basis matrix, shape ``(n_quad, n_total)``.
        """
        if isinstance(self._strategy, PerSliceStrategy):
            raise NotImplementedError(
                "basis_matrix() is not supported for PerSliceStrategy. "
                "Use KroneckerStrategy for callers that need a global "
                "basis matrix (e.g. OptimizerFitter)."
            )
        return self._strategy.basis_matrix(self._interp, vf_input, self._bkd)

    def jacobian_wrt_params(self, vf_input: Array) -> Array:
        """Jacobian of output w.r.t. active coefficients.

        Parameters
        ----------
        vf_input : Array
            Shape ``(2, ns)`` with row 0 = t, row 1 = x.

        Returns
        -------
        Array
            Shape ``(ns, nqoi, nactive)``.
        """
        if isinstance(self._strategy, PerSliceStrategy):
            raise NotImplementedError(
                "jacobian_wrt_params() is not supported for "
                "PerSliceStrategy. Use KroneckerStrategy for "
                "optimizer-based fitting."
            )
        ns = vf_input.shape[1]
        Phi = self.basis_matrix(vf_input)  # (ns, n_total)
        active = self.hyp_list().get_active_indices()
        if self._nqoi == 1:
            return self._bkd.reshape(Phi, (ns, 1, -1))[:, :, active]
        nparams = self._n_total * self._nqoi
        # d(v_q)/d(c_{i,r}) = Phi_i δ_{qr}: broadcast to axes
        # (sample, q, i, r) and flatten (i, r) to i*nqoi + r.
        eye = self._bkd.eye(self._nqoi, dtype=Phi.dtype)
        full_jac = self._bkd.reshape(
            self._bkd.reshape(Phi, (ns, 1, self._n_total, 1))
            * self._bkd.reshape(eye, (1, self._nqoi, 1, self._nqoi)),
            (ns, self._nqoi, nparams),
        )
        return full_jac[:, :, active]

    def __call__(self, vf_input: Array) -> Array:
        """Evaluate vector field.

        Parameters
        ----------
        vf_input : Array
            Shape ``(2, n)`` with row 0 = t, row 1 = x.

        Returns
        -------
        Array
            Shape ``(nqoi, n)``.
        """
        bkd = self._bkd
        t_row = vf_input[0, :]
        x_row = vf_input[1:2, :]

        # Fast path: single t
        if bkd.to_float(bkd.max(bkd.abs(t_row - t_row[0]))) < 1e-12:
            t_val = bkd.to_float(t_row[0])
            state = self._get_state(t_val)
            return self._strategy.evaluate(t_val, state, x_row, bkd)

        # General path: multiple unique t values
        unique_t = bkd.unique(t_row)
        blocks: list[Array] = []
        index_blocks: list[Array] = []
        for ii in range(unique_t.shape[0]):
            t_val = bkd.to_float(unique_t[ii])
            mask = bkd.abs(t_row - unique_t[ii]) < 1e-12
            indices = bkd.where(mask)[0]
            state = self._get_state(t_val)
            # evaluate returns (nqoi, n_k); scatter its transpose by rows
            blocks.append(
                self._strategy.evaluate(t_val, state, x_row[:, indices], bkd).T
            )
            index_blocks.append(indices)
        return _scatter_slices(blocks, index_blocks, bkd).T

    def time_nodes(self) -> Array:
        """Return the training time nodes, shape ``(n_t,)``."""
        return self._interp.t_values()

    def slice_basis_matrix(self, t_val: float, x_row: Array) -> Array:
        """Spatial basis matrix at training time ``t_val``.

        Parameters
        ----------
        t_val : float
            A training time node.
        x_row : Array
            Spatial samples, shape ``(1, n_k)``.

        Returns
        -------
        Array
            Shape ``(n_k, n_basis)``.
        """
        return self._get_state(t_val).eval(x_row)

    def set_slice_coefficients(self, t_nodes: Array, coefs: Sequence[Array]) -> None:
        """Set per-slice coefficients (``PerSliceStrategy`` only).

        Parameters
        ----------
        t_nodes : Array
            Time nodes, shape ``(n_t,)``.
        coefs : Sequence[Array]
            ``coefs[k]`` has shape ``(n_basis, nqoi)``.

        Raises
        ------
        NotImplementedError
            If the strategy is not ``PerSliceStrategy``.
        """
        if not isinstance(self._strategy, PerSliceStrategy):
            raise NotImplementedError(
                "set_slice_coefficients() needs PerSliceStrategy; fit a "
                "KroneckerStrategy VF with LeastSquaresFitter instead."
            )
        self._strategy.set_slice_coefficients(t_nodes, coefs)

    def jacobian_batch(self, vf_input: Array) -> Array:
        """Jacobian of VF output w.r.t. ``(t, x)``.

        Only the ``dv/dx`` entry (index 1) is used by
        ``compute_flow_density`` for divergence tracking.
        The ``dv/dt`` entry (index 0) is set to zero.

        Parameters
        ----------
        vf_input : Array
            Shape ``(2, n)``.

        Returns
        -------
        Array
            Shape ``(n, nqoi, 2)``.
        """
        bkd = self._bkd
        t_row = vf_input[0, :]
        x_row = vf_input[1:2, :]

        # Fast path: single t
        if bkd.to_float(bkd.max(bkd.abs(t_row - t_row[0]))) < 1e-12:
            t_val = bkd.to_float(t_row[0])
            state = self._get_state(t_val)
            dvdx = self._strategy.evaluate_deriv(
                t_val,
                state,
                x_row,
                bkd,
            )  # (n, nqoi)
            return bkd.stack([bkd.zeros_like(dvdx), dvdx], axis=2)

        # General path: multiple unique t values
        unique_t = bkd.unique(t_row)
        blocks: list[Array] = []
        index_blocks: list[Array] = []

        for ii in range(unique_t.shape[0]):
            t_val = bkd.to_float(unique_t[ii])
            mask = bkd.abs(t_row - unique_t[ii]) < 1e-12
            indices = bkd.where(mask)[0]

            state = self._get_state(t_val)
            blocks.append(
                self._strategy.evaluate_deriv(
                    t_val,
                    state,
                    x_row[:, indices],
                    bkd,
                )
            )  # (n_k, nqoi)
            index_blocks.append(indices)

        dvdx = _scatter_slices(blocks, index_blocks, bkd)  # (n, nqoi)
        return bkd.stack([bkd.zeros_like(dvdx), dvdx], axis=2)


def build_stieltjes_flow_vf(
    quad_data: FlowMatchingQuadData[Array],
    path: ProbabilityPathProtocol[Array],
    nterms: int,
    bkd: Backend[Array],
    nqoi: int = 1,
    ortho_tol: float = 1e-10,
    n_legendre: int = 1,
    per_slice: bool = False,
) -> StieltjesFlowVF[Array]:
    """Build a StieltjesFlowVF from quad data.

    Extracts unique t values from ``quad_data``, computes the interpolated
    state ``x_t = path.interpolate(t, x0, x1)`` at each t, and runs the
    Lanczos algorithm to build orthonormal polynomial bases.

    Uses ``IdentityInterpolator`` — the ODE solver must step at exactly
    the training t nodes.

    Parameters
    ----------
    quad_data : FlowMatchingQuadData
        Must have a discrete t-axis with multiple (x0, x1) pairs per t.
    path : ProbabilityPathProtocol
        Probability path for interpolation.
    nterms : int
        Number of orthonormal polynomial basis terms.
    bkd : Backend[Array]
        Computational backend.
    nqoi : int
        Number of output dimensions.
    ortho_tol : float
        Lanczos orthonormality tolerance.
    n_legendre : int
        Number of Legendre time basis terms.  Only used when
        ``per_slice=False``.
    per_slice : bool
        If True, use ``PerSliceStrategy`` (independent fit at each t_k).
        If False (default), use ``KroneckerStrategy`` (global Legendre
        time expansion).

    Returns
    -------
    StieltjesFlowVF
        Constructed vector field ready for fitting.

    Raises
    ------
    ValueError
        If quad_data has insufficient points per t value.
    """
    t_all = quad_data.t()[0, :]
    x0_all = quad_data.x0()
    x1_all = quad_data.x1()
    w_all = quad_data.weights()

    unique_t = bkd.unique(t_all)

    # Validate t-axis structure
    for ii in range(len(unique_t)):
        mask = bkd.abs(t_all - unique_t[ii]) < 1e-12
        count = int(bkd.to_float(bkd.sum(mask)))
        if count < nterms + 1:
            t_val = bkd.to_float(unique_t[ii])
            raise ValueError(
                f"Insufficient points per t value for Stieltjes with "
                f"nterms={nterms}. quad_data must be built from a tensor "
                f"product rule with a discrete t axis "
                f"(found {count} points at t={t_val:.6f}, "
                f"need at least {nterms + 1})."
            )

    factory = StieltjesBasisFactory(nterms, bkd, ortho_tol)
    t_vals_list: list[float] = []
    states: list[StieltjesBasisState[Array]] = []

    for ii in range(len(unique_t)):
        t_k = unique_t[ii]
        mask = bkd.abs(t_all - t_k) < 1e-12
        indices = bkd.where(mask)[0]

        t_slice = bkd.full((1, len(indices)), bkd.to_float(t_k))
        x0_slice = x0_all[:, indices]
        x1_slice = x1_all[:, indices]
        w_slice = w_all[indices]

        x_t_slice = path.interpolate(t_slice, x0_slice, x1_slice)
        x_t_1d = x_t_slice[0, :]

        state = factory.build(x_t_1d, w_slice)
        t_vals_list.append(bkd.to_float(t_k))
        states.append(state)

    t_arr = bkd.asarray(t_vals_list)

    interp: BasisInterpolator[Array] = IdentityInterpolator(t_arr, states, bkd)

    if per_slice:
        strategy: CoefficientStrategyType[Array] = PerSliceStrategy(bkd)
    else:
        strategy = KroneckerStrategy(bkd, n_legendre)

    return StieltjesFlowVF(interp, strategy, nqoi, bkd)
