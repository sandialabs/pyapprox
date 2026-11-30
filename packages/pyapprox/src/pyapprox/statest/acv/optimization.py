"""ACV optimization infrastructure.

This module provides:
- Allocation matrix functions for different ACV variants
- ACVObjective and ACVPartitionConstraint for sample allocation optimization
"""

from abc import ABC, abstractmethod
from typing import Generic, List, Optional

import numpy as np

from pyapprox.functions.derivatives import Derivatives
from pyapprox.statest.acv.base import ACVEstimator
from pyapprox.statest.statistics import log_determinant_variance
from pyapprox.util.backends.protocols import Array, Backend


def _recursion_columns(
    recursion_index: Array, bkd: Backend[Array]
) -> List[List[float]]:
    """The columns, as plain lists, of the allocation matrix every variant
    starts from: model ``ii`` in its own second partition (column
    ``2 ii + 1``), and the first partition of each model ``ii > 0`` (column
    ``2 ii``) that of its recursion parent's second. Built from plain
    integers: the matrix is constant data."""
    nmodels = len(recursion_index) + 1
    columns = [[0.0] * nmodels for _ in range(2 * nmodels)]
    for ii in range(nmodels):
        columns[2 * ii + 1][ii] = 1.0
    for ii in range(1, nmodels):
        parent = bkd.to_int(recursion_index[ii - 1])
        columns[2 * ii] = list(columns[2 * parent + 1])
    return columns


def _matrix_of_columns(columns: List[List[float]], bkd: Backend[Array]) -> Array:
    """The ``(nmodels, 2 nmodels)`` backend matrix of plain columns."""
    rows = [list(row) for row in zip(*columns)]
    return bkd.asarray(rows, dtype=bkd.real_dtype())


def _get_allocation_matrix_gmf(recursion_index: Array, bkd: Backend[Array]) -> Array:
    columns = _recursion_columns(recursion_index, bkd)
    for column in columns[2:]:
        # Every row above the column's last nonzero joins the partition.
        last = max(row for row, entry in enumerate(column) if entry == 1.0)
        column[:last] = [1.0] * last
    return _matrix_of_columns(columns, bkd)


def _get_allocation_matrix_acvis(recursion_index: Array, bkd: Backend[Array]) -> Array:
    columns = _recursion_columns(recursion_index, bkd)
    for ii in range(1, len(recursion_index) + 1):
        columns[2 * ii + 1] = [
            max(first, second)
            for first, second in zip(columns[2 * ii], columns[2 * ii + 1])
        ]
    return _matrix_of_columns(columns, bkd)


def _get_allocation_matrix_acvrd(recursion_index: Array, bkd: Backend[Array]) -> Array:
    return _matrix_of_columns(_recursion_columns(recursion_index, bkd), bkd)


class ACVObjective(ABC, Generic[Array]):
    """Abstract base for ACV optimization objectives.

    Satisfies ObjectiveProtocol, the objective an optimizer minimizes.
    """

    def __init__(
        self,
        scaling: float = 1,
        bkd: Optional[Backend[Array]] = None,
    ):
        self._scaling = scaling
        self._bkd = bkd
        self._est: Optional[ACVEstimator[Array]] = None
        self._target_cost: Optional[float] = None
        # No analytical derivatives exist for ACV objectives; the
        # orchestrator composes WithAutogradJacobian on an
        # autodiff-capable backend.
        self._derivs: Derivatives[Array] = Derivatives.none()

    def derivatives(self) -> Derivatives[Array]:
        """Return the derivative bundle (no analytical capability)."""
        return self._derivs

    def bkd(self) -> Backend[Array]:
        if self._bkd is None:
            raise RuntimeError("Backend not set; call set_estimator first")
        return self._bkd

    def set_target_cost(self, target_cost: float) -> None:
        self._target_cost = target_cost

    def nvars(self) -> int:
        if self._est is None:
            raise RuntimeError("Estimator not set; call set_estimator first")
        return self._est._nmodels - 1

    def nqoi(self) -> int:
        return 1

    def set_estimator(self, est: ACVEstimator[Array]) -> None:
        self._est = est
        self._bkd = est._bkd

    @abstractmethod
    def _optimization_criteria(self, est_covariance: Array) -> Array:
        raise NotImplementedError

    def _objective_value(self, partition_ratios: Array) -> Array:
        if self._est is None or self._target_cost is None:
            raise RuntimeError("Estimator/target_cost not set")
        if partition_ratios.shape[1] != 1:
            raise ValueError("partition_ratios must be a 2D array with one column")
        est_covariance = self._est._covariance_from_partition_ratios(
            self._target_cost, partition_ratios[:, 0]
        )
        return self._optimization_criteria(est_covariance) * self._scaling

    def __call__(self, samples: Array) -> Array:
        """Evaluate the objective at partition ratios of shape (nvars, 1)."""
        bkd = self.bkd()
        return bkd.atleast_2d(self._objective_value(samples))


class ACVLogDeterminantObjective(ACVObjective[Array]):
    """Log-determinant objective for ACV optimization."""

    def _optimization_criteria(self, est_covariance: Array) -> Array:
        # Only compute large eigvalues as the variance will
        # be singular when estimating variance or mean+variance
        # because of the duplicate entries in
        # the covariance matrix
        return log_determinant_variance(self.bkd(), est_covariance)


class ACVPartitionConstraint(Generic[Array]):
    """Constraint ensuring valid partition sample counts.

    Satisfies NonlinearConstraintProtocol, a constraint an optimizer
    takes.
    """

    def __init__(
        self,
        est: ACVEstimator[Array],
        target_cost: float,
    ):
        self._est = est
        self._target_cost = target_cost
        self._bkd = est._bkd
        self._lb = self._bkd.zeros((self._est._npartitions,))
        self._ub = self._bkd.full((self._est._npartitions,), np.inf)
        # No analytical derivatives; the orchestrator composes
        # WithAutogradJacobianConstraint on an autodiff-capable backend.
        # whvp stays absent so scipy uses finite differences for
        # constraint hessians (matches the legacy behavior).
        self._derivs: Derivatives[Array] = Derivatives.none()

    def derivatives(self) -> Derivatives[Array]:
        """Return the derivative bundle (no analytical capability)."""
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._est._nmodels - 1

    def nqoi(self) -> int:
        return self._est._npartitions

    def lb(self) -> Array:
        return self._lb

    def ub(self) -> Array:
        return self._ub

    def _eval_constraint(self, partition_ratios: Array) -> Array:
        if partition_ratios.ndim != 1:
            raise ValueError("partition_ratios.ndim != 1")
        nsamples = self._est._npartition_samples_from_partition_ratios(
            self._target_cost, partition_ratios
        )
        vals = nsamples - self._est._stat.min_nsamples()
        return vals

    def __call__(self, samples: Array) -> Array:
        """Evaluate constraints at partition ratios of shape (nvars, 1)."""
        return self._eval_constraint(samples[:, 0])[:, None]
