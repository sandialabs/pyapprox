"""
Minimax local OED solver.

Uses slack variable formulation to solve min_w max_i f_i(w) problems,
suitable for G-optimal designs.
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
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.riskopt.minimax.optimizer import MinimaxOptimizer
from pyapprox.util.backends.protocols import Array, Backend

from .base import LocalOEDSolverBase


class MinimaxLocalOEDSolver(LocalOEDSolverBase[Array], Generic[Array]):
    """
    Local OED solver for minimax problems (G-optimal designs).

    Transforms the problem min_w max_i f_i(w) into a constrained problem
    using a slack variable formulation:
        min_{t, w} t
        s.t. t >= f_i(w) for all i
             sum(w) = 1, w >= 0

    Parameters
    ----------
    criterion : LocalOEDCriterionProtocol[Array]
        Vector criterion returning multiple objectives (e.g., G-optimal).
        Should have nqoi() > 1 (number of prediction points).
    bkd : Backend[Array]
        Computational backend.
    optimizer : OEDOptimizerProtocol[Array], optional
        The run that solves the slack-variable problem; it holds no
        per-solve state. If None, :meth:`default_optimizer` (SciPy's
        trust-constr with its default options).

    Examples
    --------
    >>> criterion = GOptimalCriterion(design_matrices, pred_factors, bkd)
    >>> solver = MinimaxLocalOEDSolver(criterion, bkd)
    >>> optimal_weights = solver.construct()
    """

    def __init__(
        self,
        criterion: LocalOEDCriterionProtocol[Array],
        bkd: Backend[Array],
        optimizer: Optional[OEDOptimizerProtocol[Array]] = None,
    ) -> None:
        super().__init__(criterion, bkd)
        if optimizer is not None:
            check_oed_optimizer(optimizer)
        self._optimizer = optimizer
        self._minimax: Optional[MinimaxOptimizer[Array]] = None
        self._result: Optional[OEDOptimizationResultProtocol[Array]] = None

    def optimizer(self) -> Optional[OEDOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> OEDOptimizerProtocol[Array]:
        """The run used when none is injected: SciPy's trust-constr with
        its default options."""
        return default_oed_optimizer(self._bkd)

    def _create_extended_simplex_constraint(
        self, n_slack: int = 1
    ) -> PyApproxLinearConstraint[Array]:
        """
        Create simplex constraint extended for slack variables.

        The minimax optimizer prepends slack variable(s) to the optimization
        vector, so the constraint matrix needs leading zero column(s).

        Parameters
        ----------
        n_slack : int
            Number of slack variables prepended to the vector.

        Returns
        -------
        PyApproxLinearConstraint[Array]
            Extended simplex constraint: [0...0, 1...1] @ [t, w] = 1
        """
        nvars = self.nvars()
        zeros = self._bkd.zeros((1, n_slack))
        ones = self._bkd.ones((1, nvars))
        A = self._bkd.hstack([zeros, ones])
        lb = self._bkd.ones((1,))
        ub = self._bkd.ones((1,))
        return PyApproxLinearConstraint(A, lb, ub, self._bkd)

    def construct(self, init_weights: Optional[Array] = None) -> Array:
        """
        Find optimal design weights using minimax optimization.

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
        # MinimaxOptimizer adds 1 slack variable (t), so extend the constraint
        simplex_constraint = self._create_extended_simplex_constraint(n_slack=1)

        # Use MinimaxOptimizer with simplex constraint
        minimax = MinimaxOptimizer(
            model=self._criterion,
            bounds=bounds,
            constraints=[simplex_constraint],
            optimizer=(
                self.default_optimizer() if self._optimizer is None else self._optimizer
            ),
        )

        result = minimax.minimize(init_weights)
        self._result = result
        self._minimax = minimax

        # Extract original weights (without slack variable)
        return minimax.extract_original_variables(result.optima())

    def get_minimax_value(self) -> Array:
        """
        Get the minimax value (maximum prediction variance).

        Returns
        -------
        Array
            Minimax value t. Shape: (1, 1)

        Raises
        ------
        AttributeError
            If construct() has not been called yet.
        """
        if self._result is None or self._minimax is None:
            raise AttributeError("No result available. Call construct() first.")
        return self._minimax.get_minimax_value(self._result.optima())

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
