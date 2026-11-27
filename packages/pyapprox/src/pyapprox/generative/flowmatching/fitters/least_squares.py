"""Least-squares fitters for flow matching.

Solve the CFM loss in one shot via weighted least squares, exploiting a
vector field that is linear in its coefficients. The fitters, not the
vector fields, do the fitting: they evaluate the VF's basis matrix, call
an injected solver with the combined quadrature-times-time weights, and
set the VF's coefficients.

- ``LeastSquaresFitter``: one global solve, for VFs exposing a global
  basis matrix (``BasisExpansion``, ``StieltjesFlowVF`` with
  ``KroneckerStrategy``).
- ``PerSliceLeastSquaresFitter``: one solve per training time node, for
  ``StieltjesFlowVF`` with ``PerSliceStrategy``.
"""

import copy
from dataclasses import dataclass
from typing import Generic, Optional, Protocol, Sequence, runtime_checkable

from pyapprox.generative.flowmatching.fitters.results import (
    FlowMatchingFitResult,
)
from pyapprox.generative.flowmatching.protocols import (
    ProbabilityPathProtocol,
    TimeWeightProtocol,
)
from pyapprox.generative.flowmatching.quad_data import (
    FlowMatchingQuadData,
)
from pyapprox.generative.flowmatching.time_weight import UniformWeight
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class WeightedLinearSolverProtocol(Protocol, Generic[Array]):
    """A weighted linear least-squares solver, as these fitters call it."""

    def solve(
        self, basis_matrix: Array, values: Array, weights: Optional[Array] = None
    ) -> Array:
        """Return coefficients, shape (nterms, nqoi).

        ``basis_matrix`` has shape (nsamples, nterms), ``values``
        (nsamples, nqoi) and ``weights`` (nsamples,).
        """
        ...


@runtime_checkable
class LinearInCoefficientsVFProtocol(Protocol, Generic[Array]):
    """A vector field linear in its coefficients, fitted globally."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the input dimension."""
        ...

    def nqoi(self) -> int:
        """Return the output dimension."""
        ...

    def __call__(self, samples: Array) -> Array:
        """Evaluate at inputs of shape (nvars, n); returns (nqoi, n)."""
        ...

    def basis_matrix(self, samples: Array) -> Array:
        """Return the basis matrix at the inputs, shape (n, nterms)."""
        ...

    def set_coefficients(self, coef: Array) -> None:
        """Set coefficients of shape (nterms, nqoi)."""
        ...


@runtime_checkable
class PerSliceVFProtocol(Protocol, Generic[Array]):
    """A vector field with independent coefficients per time node."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the input dimension."""
        ...

    def nqoi(self) -> int:
        """Return the output dimension."""
        ...

    def __call__(self, samples: Array) -> Array:
        """Evaluate at inputs of shape (nvars, n); returns (nqoi, n)."""
        ...

    def time_nodes(self) -> Array:
        """Return the training time nodes, shape (n_t,)."""
        ...

    def slice_basis_matrix(self, t_val: float, x_row: Array) -> Array:
        """Return the spatial basis matrix at a time node, (n_k, n_basis)."""
        ...

    def set_slice_coefficients(self, t_nodes: Array, coefs: Sequence[Array]) -> None:
        """Set one (n_basis, nqoi) coefficient block per time node."""
        ...


def _default_solver(bkd: Backend[Array]) -> WeightedLinearSolverProtocol[Array]:
    from pyapprox.optimization.linear import LeastSquaresSolver

    return LeastSquaresSolver(bkd)


@dataclass(frozen=True)
class _TrainingData(Generic[Array]):
    """VF inputs, targets and combined weights at the quadrature nodes."""

    vf_input: Array
    u_t: Array
    weights: Array

    def loss(self, v_t: Array, bkd: Backend[Array]) -> float:
        """Weighted CFM loss of the VF values ``v_t``."""
        diff = v_t - self.u_t
        return bkd.to_float(bkd.sum(self.weights * bkd.sum(diff * diff, axis=0)))


def _training_data(
    path: ProbabilityPathProtocol[Array],
    quad_data: FlowMatchingQuadData[Array],
    time_weight: Optional[TimeWeightProtocol[Array]],
    bkd: Backend[Array],
) -> _TrainingData[Array]:
    tw = time_weight if time_weight is not None else UniformWeight(bkd)
    t = quad_data.t()
    x0 = quad_data.x0()
    x1 = quad_data.x1()
    x_t = path.interpolate(t, x0, x1)
    c = quad_data.c()
    vf_input = bkd.vstack([t, x_t]) if c is None else bkd.vstack([t, x_t, c])
    weights = quad_data.weights() * tw(t)[0, :]
    if weights.shape != (quad_data.n_quad(),):
        raise ValueError(
            f"Expected combined weights shape ({quad_data.n_quad()},), "
            f"got {weights.shape}"
        )
    return _TrainingData(vf_input, path.target_field(t, x0, x1), weights)


class LeastSquaresFitter(Generic[Array]):
    """Direct weighted least-squares fitter for linear-in-coefficient VFs.

    The CFM loss of such a VF is quadratic in the coefficients,
    ``L(theta) = ||W^{1/2}(Phi @ theta - U)||^2_F``, so one weighted
    solve minimizes it.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    solver : WeightedLinearSolverProtocol[Array], optional
        Solver called with the basis matrix, targets and combined
        weights. Defaults to ``LeastSquaresSolver``.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        solver: Optional[WeightedLinearSolverProtocol[Array]] = None,
    ) -> None:
        if solver is not None and not isinstance(solver, WeightedLinearSolverProtocol):
            raise TypeError(
                "solver must satisfy WeightedLinearSolverProtocol, got "
                f"{type(solver).__name__}"
            )
        self._bkd = bkd
        self._solver = solver if solver is not None else _default_solver(bkd)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def fit(
        self,
        vf: LinearInCoefficientsVFProtocol[Array],
        path: ProbabilityPathProtocol[Array],
        quad_data: FlowMatchingQuadData[Array],
        time_weight: Optional[TimeWeightProtocol[Array]] = None,
    ) -> FlowMatchingFitResult[Array]:
        """Fit a vector field via weighted least squares.

        Parameters
        ----------
        vf : LinearInCoefficientsVFProtocol[Array]
            Vector field to fit. Deep-copied; the argument is unchanged.
        path : ProbabilityPathProtocol[Array]
            Probability path defining interpolation.
        quad_data : FlowMatchingQuadData[Array]
            Pre-assembled quadrature data.
        time_weight : TimeWeightProtocol[Array], optional
            Time-dependent weight. Defaults to uniform.

        Returns
        -------
        FlowMatchingFitResult[Array]
            Result containing the fitted VF and training loss.
        """
        bkd = self._bkd
        fitted_vf = copy.deepcopy(vf)
        data = _training_data(path, quad_data, time_weight, bkd)

        basis_mat = fitted_vf.basis_matrix(data.vf_input)
        coef = self._solver.solve(basis_mat, data.u_t.T, data.weights)
        fitted_vf.set_coefficients(coef)

        return FlowMatchingFitResult(
            surrogate=fitted_vf,
            training_loss=data.loss(fitted_vf(data.vf_input), bkd),
        )


class PerSliceLeastSquaresFitter(Generic[Array]):
    """Weighted least-squares fit at each training time node.

    For each time node t_k, solves for the spatial coefficients from the
    samples at t_k with the injected solver and those samples' combined
    weights.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    solver : WeightedLinearSolverProtocol[Array], optional
        Solver called once per time node. Defaults to
        ``LeastSquaresSolver``.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        solver: Optional[WeightedLinearSolverProtocol[Array]] = None,
    ) -> None:
        if solver is not None and not isinstance(solver, WeightedLinearSolverProtocol):
            raise TypeError(
                "solver must satisfy WeightedLinearSolverProtocol, got "
                f"{type(solver).__name__}"
            )
        self._bkd = bkd
        self._solver = solver if solver is not None else _default_solver(bkd)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def fit(
        self,
        vf: PerSliceVFProtocol[Array],
        path: ProbabilityPathProtocol[Array],
        quad_data: FlowMatchingQuadData[Array],
        time_weight: Optional[TimeWeightProtocol[Array]] = None,
    ) -> FlowMatchingFitResult[Array]:
        """Fit independent coefficients at each training time node.

        Parameters
        ----------
        vf : PerSliceVFProtocol[Array]
            Vector field to fit. Deep-copied; the argument is unchanged.
        path : ProbabilityPathProtocol[Array]
            Probability path defining interpolation.
        quad_data : FlowMatchingQuadData[Array]
            Pre-assembled quadrature data; every sample's t must be one
            of the VF's time nodes.
        time_weight : TimeWeightProtocol[Array], optional
            Time-dependent weight. Defaults to uniform.

        Returns
        -------
        FlowMatchingFitResult[Array]
            Result containing the fitted VF and training loss.
        """
        bkd = self._bkd
        fitted_vf = copy.deepcopy(vf)
        data = _training_data(path, quad_data, time_weight, bkd)
        t_row = data.vf_input[0, :]
        x_row = data.vf_input[1:2, :]

        t_nodes = fitted_vf.time_nodes()
        coefs: list[Array] = []
        for kk in range(t_nodes.shape[0]):
            t_val = bkd.to_float(t_nodes[kk])
            indices = bkd.where(bkd.abs(t_row - t_val) < 1e-12)[0]
            phi = fitted_vf.slice_basis_matrix(t_val, x_row[:, indices])
            coefs.append(
                self._solver.solve(phi, data.u_t[:, indices].T, data.weights[indices])
            )
        fitted_vf.set_slice_coefficients(t_nodes, coefs)

        return FlowMatchingFitResult(
            surrogate=fitted_vf,
            training_loss=data.loss(fitted_vf(data.vf_input), bkd),
        )
