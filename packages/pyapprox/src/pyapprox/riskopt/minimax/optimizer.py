"""
Minimax optimizer.

Wraps a constrained optimizer to solve min_x max_i f_i(x).
"""

from typing import Generic, Optional, Sequence

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.riskopt.optimizer_protocol import (
    RiskConstraint,
    RiskOptimizationResultProtocol,
    RiskOptimizerProtocol,
    check_risk_optimizer,
    default_risk_optimizer,
)
from pyapprox.util.backends.protocols import Array, Backend

from .constraint import MinimaxConstraint
from .objective import MinimaxObjective
from .protocols import MultiQoIObjectiveProtocol


class MinimaxOptimizer(Generic[Array]):
    """
    Optimizer for minimax problems: min_x max_i f_i(x).

    Transforms the minimax problem into a constrained optimization:
        min_{t, x} t
        s.t. t >= f_i(x) for all i
             original constraints (adjusted for slack variable)

    Parameters
    ----------
    model : MultiQoIObjectiveProtocol[Array]
        Multi-output objective function to minimize the maximum of.
    bounds : Array
        Bounds for the original optimization variables. Shape: (nmodel_vars, 2)
    constraints : Optional[Sequence[RiskConstraint[Array]]]
        Additional constraints, over the full variables [t, x] (a
        constraint on x is padded with one leading zero column).
    optimizer : Optional[RiskOptimizerProtocol[Array]]
        The run that solves the transformed problem; it holds no
        per-solve state. If None, :meth:`default_optimizer` (SciPy's
        trust-constr with its default options).

    Notes
    -----
    The slack variable t has bounds [-inf, inf] by default.
    The original bounds are applied to variables x.
    """

    def __init__(
        self,
        model: MultiQoIObjectiveProtocol[Array],
        bounds: Array,
        constraints: Optional[Sequence[RiskConstraint[Array]]] = None,
        optimizer: Optional[RiskOptimizerProtocol[Array]] = None,
    ) -> None:
        if optimizer is not None:
            check_risk_optimizer(optimizer)
        self._model = model
        self._bkd = model.bkd()
        self._original_bounds = bounds
        self._additional_constraints = list(constraints or [])
        self._optimizer = optimizer

        self._setup_transformed_problem()

    def bkd(self) -> Backend[Array]:
        """Get computational backend."""
        return self._bkd

    def optimizer(self) -> Optional[RiskOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> RiskOptimizerProtocol[Array]:
        """The run used when none is injected: SciPy's trust-constr with
        its default options."""
        return default_risk_optimizer(self._bkd)

    def _setup_transformed_problem(self) -> None:
        """Set up the transformed optimization problem."""
        nmodel_vars = self._model.nvars()

        # Create minimax objective: just returns t
        self._objective = MinimaxObjective(nmodel_vars, self._bkd)

        # Create minimax constraint: t >= f_i(x)
        self._minimax_constraint = MinimaxConstraint(self._model)

        # Extend bounds to include slack variable t
        # t has bounds [-inf, inf] (or could use [min_possible, inf])
        slack_bounds = self._bkd.reshape(
            self._bkd.asarray([-float("inf"), float("inf")]), (1, 2)
        )
        self._bounds = self._bkd.vstack([slack_bounds, self._original_bounds])

    def minimize(
        self, init_guess: Optional[Array] = None
    ) -> RiskOptimizationResultProtocol[Array]:
        """
        Solve the minimax optimization problem.

        Parameters
        ----------
        init_guess : Optional[Array]
            Initial guess for original variables x. Shape: (nmodel_vars, 1)
            If None, uses uniform initialization within bounds.

        Returns
        -------
        RiskOptimizationResultProtocol[Array]
            Optimization result. The optima includes [t, x] where t is the
            minimax value and x are the optimal variables.
        """
        if init_guess is None:
            # Initialize x at center of bounds
            lower = self._original_bounds[:, 0:1]
            upper = self._original_bounds[:, 1:2]
            init_x = (lower + upper) / 2
        else:
            init_x = init_guess

        # Evaluate model at initial x to get smart initial value for t
        f_vals = self._model(init_x)  # Shape: (nqoi, 1)

        # Initialize t to max of objectives (ensures feasibility)
        init_t = self._bkd.reshape(self._bkd.max(f_vals), (1, 1))

        init_full = self._bkd.vstack([init_t, init_x])

        # Collect all constraints
        all_constraints: list[RiskConstraint[Array]] = [self._minimax_constraint]
        all_constraints.extend(self._additional_constraints)

        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )
        return optimizer.minimize(
            Formulation(
                BackendObjective(self._objective),
                self._bounds,
                tuple(all_constraints),
            ),
            Iterate(init_full),
        )

    def extract_original_variables(self, optima: Array) -> Array:
        """
        Extract original variables from optimization result.

        Parameters
        ----------
        optima : Array
            Full optimization result [t, x]. Shape: (nvars, 1)

        Returns
        -------
        Array
            Original variables x. Shape: (nmodel_vars, 1)
        """
        return optima[1:]

    def get_minimax_value(self, optima: Array) -> Array:
        """
        Get the minimax value from optimization result.

        Parameters
        ----------
        optima : Array
            Full optimization result [t, x]. Shape: (nvars, 1)

        Returns
        -------
        Array
            Minimax value t. Shape: (1, 1)
        """
        return self._bkd.reshape(optima[0, 0], (1, 1))
