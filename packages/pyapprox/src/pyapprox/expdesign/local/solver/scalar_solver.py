"""
Local OED solver for scalar criteria (D, A, C, I-optimal).

Poses the design problem (weights in [0, 1] summing to one) and runs an
injected optimizer on it.
"""

from typing import Generic, Optional

from pyapprox.expdesign.local.protocols.criterion import (
    LocalOEDCriterionProtocol,
)
from pyapprox.expdesign.local.protocols.solver import (
    OEDOptimizationResultProtocol,
    OEDOptimizerProtocol,
    check_oed_optimizer,
    default_oed_optimizer,
)
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Backend

from .base import LocalOEDSolverBase


class LocalOEDSolver(LocalOEDSolverBase[Array], Generic[Array]):
    """
    Local OED solver for scalar criteria: minimizes the criterion over
    design weights in [0, 1] summing to one, with the injected optimizer
    (SciPy's trust-constr by default).

    Suitable for scalar criteria (nqoi=1) such as D-optimal, A-optimal,
    C-optimal, and I-optimal.

    Parameters
    ----------
    criterion : LocalOEDCriterionProtocol[Array]
        Scalar criterion to minimize (must have nqoi() == 1).
    bkd : Backend[Array]
        Computational backend.
    optimizer : OEDOptimizerProtocol[Array], optional
        The run that minimizes the criterion under the simplex constraint;
        it holds no per-solve state. If None, :meth:`default_optimizer`
        (SciPy's trust-constr with its default options).

    Raises
    ------
    ValueError
        If criterion has nqoi() > 1 (use MinimaxLocalOEDSolver instead).

    Examples
    --------
    >>> criterion = DOptimalCriterion(design_matrices, bkd)
    >>> solver = LocalOEDSolver(criterion, bkd)
    >>> optimal_weights = solver.construct()
    """

    def __init__(
        self,
        criterion: LocalOEDCriterionProtocol[Array],
        bkd: Backend[Array],
        optimizer: Optional[OEDOptimizerProtocol[Array]] = None,
    ) -> None:
        super().__init__(criterion, bkd)
        if criterion.nqoi() != 1:
            raise ValueError(
                f"LocalOEDSolver requires scalar criterion (nqoi=1), "
                f"got nqoi={criterion.nqoi()}. Use MinimaxLocalOEDSolver for "
                f"vector criteria like G-optimal."
            )
        if optimizer is not None:
            check_oed_optimizer(optimizer)
        self._optimizer = optimizer
        self._result: Optional[OEDOptimizationResultProtocol[Array]] = None

    def optimizer(self) -> Optional[OEDOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> OEDOptimizerProtocol[Array]:
        """The run used when none is injected: SciPy's trust-constr with
        its default options."""
        return default_oed_optimizer(self._bkd)

    def construct(self, init_weights: Optional[Array] = None) -> Array:
        """
        Find optimal design weights with the optimizer.

        Parameters
        ----------
        init_weights : Array, optional
            Initial design weights. Shape: (nvars, 1)
            If None, uses uniform weights.

        Returns
        -------
        Array
            Optimal design weights. Shape: (nvars, 1)
        """
        if init_weights is None:
            init_weights = self._default_init_weights()

        bounds = self._create_bounds()
        simplex_constraint = self._create_simplex_constraint()

        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )
        result = optimizer.minimize(
            Formulation(
                BackendObjective(self._criterion), bounds, (simplex_constraint,)
            ),
            Iterate(init_weights),
        )
        self._result = result

        return result.optima()

    def get_result(self) -> OEDOptimizationResultProtocol[Array]:
        """
        Get the full optimization result.

        Returns
        -------
        OEDOptimizationResultProtocol
            Full optimization result including convergence info.

        Raises
        ------
        AttributeError
            If construct() has not been called yet.
        """
        if self._result is None:
            raise AttributeError("No result available. Call construct() first.")
        return self._result
