"""Tolerance-driven sample allocation for GroupACV estimators.

:class:`~pyapprox.statest.groupacv.allocation.GroupACVAllocationOptimizer`
minimizes an estimator criterion subject to a budget. This module solves
the dual problem, minimizing cost subject to an accuracy requirement, for
a caller who knows the accuracy they need rather than the budget they
have.

The two directions are separate classes rather than two methods on one.
They put different objects in the objective and constraint roles -- cost
becomes the objective and the accuracy requirement the constraint -- so
a single class would carry four role-slots of which any one call uses
two, and its ``_objective`` attribute would mean the minimized quantity
in one method and the constrained quantity in the other.

The requirement is the same object the Monte Carlo and control variate
allocators take (:class:`~pyapprox.statest.tolerance.ToleranceConstraintProtocol`),
so every estimator family is priced on one tolerance.
"""

from typing import Callable, Generic, Optional, Tuple

from pyapprox.statest.groupacv._allocation_common import (
    raw_bounds,
    solve_in_variable_space,
)
from pyapprox.statest.groupacv.base import BaseGroupACVEstimator
from pyapprox.statest.groupacv.optimization import (
    GroupACVCostObjective,
    GroupACVRequirementConstraint,
)
from pyapprox.statest.groupacv.optimizer_protocol import (
    GroupACVAllocationOptimizerProtocol,
    check_allocation_optimizer,
)
from pyapprox.statest.groupacv.result import GroupACVToleranceResult
from pyapprox.statest.groupacv.variable_space import AllocationProblemConfig
from pyapprox.statest.tolerance import ToleranceConstraintProtocol
from pyapprox.util.backends.protocols import Array, Backend

# Bound on the search for a feasible reference allocation. The search
# scales a uniform allocation geometrically, so the cap admits
# allocations far beyond any affordable budget before declaring a
# tolerance unreachable.
_MAX_REFERENCE_DOUBLINGS = 60

# Slack allowed when judging whether a relaxed solution met the
# requirement. The optimum lies on the constraint boundary, so a
# converged solver lands within rounding of it -- measured at ~1e-13 --
# while a solver that stopped without restoring feasibility misses by
# ~1e-1. Anything between those leaves the result reported as a
# failure, which is the safe direction.
_FEASIBILITY_RTOL = 1e-8


def default_tolerance_optimizer(
    bkd: Backend[Array],
) -> GroupACVAllocationOptimizerProtocol[Array]:
    """Create the default optimizer for tolerance-driven allocation:
    trust-constr, gtol 1e-8, at most 3000 iterations, on ``bkd``'s arrays.

    A trust region using the constraints' second derivatives, without
    the budget-driven path's global phase: cost is linear in the sample
    counts, so there are no local minima for a global search to escape,
    and the feasible reference allocation already starts the solve
    inside the constraint.

    Not the budget-driven path's sequential least squares. That path
    minimizes a curved criterion under a *linear* cost constraint, which
    sequential least squares handles well; this one minimizes linear
    cost under a *curved* accuracy constraint, and sequential least
    squares linearizes the constraints at every step, so all of the
    difficulty sits where it approximates. Measured on independent-
    sampling estimators with one, two and three statistics of very
    different size, under trace, log-determinant and per-statistic
    standard-error requirements: the trust region, using the analytical
    constraint Hessians, reached the optimum in all six, while
    sequential least squares failed between one and three of them
    depending on how the constraint rows were scaled.

    Paired with the log-space variables the allocator configures by
    default. Estimators without analytical derivatives (nested and tree
    sampling) give it a quasi-Newton Hessian instead, and neither solver
    is reliable there; both the solver and the variable scaling are
    caller-replaceable.
    """
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), gtol=1e-8, maxiter=3000)


class GroupACVToleranceAllocator(Generic[Array]):
    """Find the cheapest GroupACV allocation meeting an accuracy requirement.

    The objective is always the total cost, so it is built internally
    from the estimator's cost model and is not a constructor argument.
    Only the optimizer, the problem configuration, and the accuracy
    requirement itself are supplied by the caller: an injected objective
    could silently stop the allocator minimizing cost while its name
    still claimed otherwise.
    """

    def __init__(
        self,
        estimator: BaseGroupACVEstimator[Array],
        optimizer: Optional[GroupACVAllocationOptimizerProtocol[Array]] = None,
        problem_config: Optional[AllocationProblemConfig] = None,
    ) -> None:
        self._est = estimator
        self._bkd = estimator._bkd
        self._cost_objective: GroupACVCostObjective[Array] = GroupACVCostObjective(
            self._bkd
        )
        self._cost_objective.set_estimator(estimator)
        if optimizer is None:
            optimizer = default_tolerance_optimizer(self._bkd)
        check_allocation_optimizer(optimizer)
        self._optimizer = optimizer
        if problem_config is None:
            # Log-space variables, matching the budget-driven recipe.
            # Model costs span orders of magnitude, so in raw sample
            # counts the gradient with respect to the cheap partitions
            # is far smaller than the one with respect to the
            # high-fidelity partition, and a solver stops early on the
            # directions that barely register. Measured on a nested
            # estimator: raw counts stop at the reference allocation,
            # log-space reaches the optimum.
            problem_config = AllocationProblemConfig(variable_scaling="log")
        self._config = problem_config

    def _uniform_allocation(self, multiplier: float) -> Array:
        """Uniform allocation with ``multiplier`` samples per partition."""
        return self._bkd.full((self._est.npartitions(),), multiplier)

    def _feasible_reference(
        self,
        excess: Callable[[Array], float],
        description: str,
        min_nhf_samples: int,
    ) -> Array:
        """Return a uniform allocation meeting the requirement.

        Scaling a uniform allocation up decreases the estimator
        covariance in every partition, so growing the multiplier
        geometrically reaches the requirement whenever any allocation
        does. The result bounds the optimum from above -- it is
        feasible, so the cheapest feasible allocation costs no more --
        and is a feasible starting point for the solve.

        ``excess`` is how far an allocation is from meeting the
        requirement, at or below zero when it does.
        """
        multiplier = float(
            max(min_nhf_samples, self._config.resolve_bounds_lb(self._est._stat))
        )
        multiplier = max(multiplier, 1.0)
        for _ in range(_MAX_REFERENCE_DOUBLINGS):
            allocation = self._uniform_allocation(multiplier)
            if excess(allocation) <= 0.0:
                return allocation
            multiplier *= 2.0
        raise ValueError(
            f"{description} is not achievable: it is still unmet at "
            f"{multiplier:g} samples in every partition. The "
            "estimator covariance has a nonzero infimum for this model set, "
            "so no budget attains this tolerance; loosen it or add models."
        )

    def _round_up_to_tolerance(self, relaxed: Array, min_nhf_samples: int) -> Array:
        """Round up to integer sample counts.

        Rounds up rather than down. The relaxed solution sits on the
        accuracy boundary, so discarding fractional parts would land
        just inside the infeasible side -- the opposite of the
        budget-driven path, which rounds down to stay under budget.

        Rounding up is the whole of the step. A relaxed solution that
        genuinely sits on the boundary is feasible once its counts are
        raised to the next integer, so if the result still misses the
        tolerance the relaxed point was infeasible by more than a
        fractional sample -- the optimizer stopped short of the
        constraint. The caller checks for that and reports it, rather
        than adding samples until the requirement is met: repair would
        return a feasible but needlessly expensive allocation while
        reporting success, hiding the optimizer failure behind a
        silently suboptimal answer when cost is the quantity the caller
        asked to minimize.
        """
        bkd = self._bkd
        bounds_lb = self._config.resolve_bounds_lb(self._est._stat)
        npartition_samples = bkd.ceil(relaxed - 1e-10)
        return bkd.maximum(
            npartition_samples, bkd.full(relaxed.shape, float(bounds_lb))
        )

    def _drop_idle_partitions(
        self,
        allocation: Array,
        relaxed: Array,
        excess: Callable[[Array], float],
        min_nhf_samples: int,
    ) -> Array:
        """Zero the partitions the solver left idle, where that stays feasible.

        Sample counts are solved in log space, so a partition cannot reach
        zero: one that does not help is driven to its lower bound instead,
        and rounding up turns that fraction of a sample into a whole one
        -- billing a partition the solution does not use. A partition
        within one sample of its lower bound is a candidate. Candidates
        are tried most expensive first, and each is dropped only if the
        requirement and the high-fidelity floor still hold without it, so
        the result is feasible and never costs more than ``allocation``.
        """
        bkd = self._bkd
        npartitions = int(allocation.shape[0])
        bounds_lb = self._config.resolve_bounds_lb(self._est._stat)

        def without(current: Array, partition: int) -> Array:
            mask = bkd.asarray(
                [0.0 if jj == partition else 1.0 for jj in range(npartitions)]
            )
            return current * mask

        def saving(partition: int) -> float:
            return bkd.to_float(
                self._est._estimator_cost(allocation)
                - self._est._estimator_cost(without(allocation, partition))
            )

        candidates = [
            partition
            for partition in range(npartitions)
            if bkd.to_float(relaxed[partition]) - bounds_lb < 1.0
            and bkd.to_float(allocation[partition]) > 0.0
        ]
        for partition in sorted(candidates, key=saving, reverse=True):
            trial = without(allocation, partition)
            nhf = self._est._compute_nsamples_per_model(trial)[0]
            if bkd.to_float(nhf) >= min_nhf_samples and excess(trial) <= 0.0:
                allocation = trial
        return allocation

    def _build_result(
        self,
        npartition_samples: Array,
        relaxed: Optional[Array],
        success: bool,
        message: str,
        round_nsamples: bool,
        report: Callable[[Array], Array],
        final_iterate: Optional[Array] = None,
    ) -> GroupACVToleranceResult[Array]:
        """Assemble a result from a final allocation.

        ``report`` gives the requirement's achieved value, shape ``(1,)``;
        ``final_iterate`` is where the optimizer stopped, if it ran.
        """
        bkd = self._bkd
        nsamples_per_model = self._est._compute_nsamples_per_model(npartition_samples)
        total_cost = bkd.to_float(self._est._estimator_cost(npartition_samples))
        constraint_value = report(npartition_samples)
        if round_nsamples:
            npartition_samples = bkd.asarray(
                npartition_samples, dtype=bkd.index_dtype()
            )
            nsamples_per_model = bkd.asarray(
                nsamples_per_model, dtype=bkd.index_dtype()
            )
        return GroupACVToleranceResult(
            npartition_samples=npartition_samples,
            nsamples_per_model=nsamples_per_model,
            total_cost=total_cost,
            constraint_value=constraint_value,
            success=success,
            message=message,
            relaxed_npartition_samples=relaxed,
            final_iterate=final_iterate,
        )

    def _best_feasible(
        self,
        reference: Array,
        final_iterate: Optional[Array],
        excess: Callable[[Array], float],
        min_nhf_samples: int,
        round_nsamples: bool,
    ) -> Tuple[Array, Array]:
        """The cheapest allocation known to meet the requirement.

        A failed solve can still stop at a point that, rounded up, meets
        the requirement -- a solver out of iterations is often most of the
        way there -- and that is a better allocation than the reference.
        It is used only if it meets the requirement and the high-fidelity
        floor and costs less; otherwise the reference, which meets the
        requirement by construction. Returns the allocation and the
        continuous one it came from.
        """
        if final_iterate is None:
            return reference, reference
        candidate = final_iterate
        if round_nsamples:
            candidate = self._round_up_to_tolerance(final_iterate, min_nhf_samples)
        nhf = self._bkd.to_float(self._est._compute_nsamples_per_model(candidate)[0])
        # Written so that a NaN excess, from a solver that wandered off,
        # rejects the candidate rather than accepting it.
        if nhf < min_nhf_samples or not excess(candidate) <= 0.0:
            return reference, reference
        if round_nsamples:
            candidate = self._drop_idle_partitions(
                candidate, final_iterate, excess, min_nhf_samples
            )
        if self._cost(candidate) < self._cost(reference):
            return candidate, final_iterate
        return reference, reference

    def _cost(self, allocation: Array) -> float:
        return self._bkd.to_float(self._est._estimator_cost(allocation))

    def _fail(
        self,
        reference: Array,
        start: Array,
        final_iterate: Optional[Array],
        message: str,
        round_nsamples: bool,
        report: Callable[[Array], Array],
        excess: Callable[[Array], float],
        min_nhf_samples: int,
        allow_failures: bool,
    ) -> GroupACVToleranceResult[Array]:
        """Report a failed solve: return it if allowed, otherwise raise.

        The returned allocation is the best feasible one available, so
        its cost is a real number and nothing in the result looks wrong
        but the flag; where the optimizer stopped is kept beside it as
        ``final_iterate``. The error states the costs side by side, so
        how far the fallback is from an answer is read off the message,
        not inferred later.
        """
        allocation, relaxed = self._best_feasible(
            reference, final_iterate, excess, min_nhf_samples, round_nsamples
        )
        result = self._build_result(
            allocation,
            relaxed,
            False,
            message,
            round_nsamples,
            report,
            final_iterate,
        )
        if allow_failures:
            return result
        detail = (
            f"{message}. The best feasible allocation found costs "
            f"{result.total_cost:.6g}; the feasible reference costs "
            f"{self._cost(reference):.6g}"
        )
        if final_iterate is not None:
            detail += (
                "; the optimizer stopped at an allocation costing "
                f"{self._cost(final_iterate):.6g}"
            )
            # Whether it stepped at all, for any optimizer: a solve that
            # broke down on its first step stops where it started.
            if self._bkd.allclose(final_iterate, start, rtol=1e-8, atol=0.0):
                detail += ", which is where it started: it took no step"
        raise RuntimeError(
            f"{detail}. Pass allow_failures=True to receive the best "
            "feasible allocation and the final iterate."
        )

    def allocate_for_tolerance(
        self,
        constraint: ToleranceConstraintProtocol[Array],
        *,
        init_guess: Optional[Array] = None,
        round_nsamples: bool = True,
        max_cost: Optional[float] = None,
        allow_failures: bool = False,
    ) -> GroupACVToleranceResult[Array]:
        """Find the cheapest allocation meeting an accuracy requirement.

        The requirement is the same object the Monte Carlo and control
        variate allocators take, so every estimator family is priced on
        one tolerance. Each of its rows becomes a smooth constraint, so a
        requirement on every statistic separately -- every marginal
        standard error within tolerance -- is held exactly, where a
        scalar criterion could let one statistic exceed it inside an
        acceptable aggregate.

        The high-fidelity model gets at least the statistic's
        ``min_nsamples()``: the fewest samples it can be estimated from,
        two for a variance. The Monte Carlo and control variate
        allocators take their floor from the statistic alike.

        Parameters
        ----------
        constraint : ToleranceConstraintProtocol
            The accuracy requirement, carrying its own tolerance and
            units.
        init_guess : Array, optional
            Initial guess, shape (npartitions, 1). Defaults to a
            feasible uniform allocation found by scaling.
        round_nsamples : bool, optional
            Whether to round the result to integers. Default is True.
        max_cost : float, optional
            Cost ceiling for the search. Supplying it skips the search
            for a feasible reference allocation.
        allow_failures : bool, optional
            Return a failed solve instead of raising: the result then has
            ``success=False``, holds the cheapest allocation known to meet
            the requirement -- the optimizer's final iterate rounded up if
            that meets it and costs less, otherwise the feasible
            reference -- and keeps the final iterate itself as
            ``final_iterate``, to restart from. Default is False, because
            that allocation meets the requirement and has a real cost: a
            caller reading the cost without checking ``success`` would
            take a possibly much dearer allocation for the answer.

        Returns
        -------
        GroupACVToleranceResult
            The allocation, its cost, and the requirement's achieved
            value, in the units it states.

        Raises
        ------
        TypeError
            If ``constraint`` does not satisfy the protocol.
        ValueError
            If no allocation attains the requirement.
        RuntimeError
            If the optimizer fails, stops at an allocation missing the
            requirement, or stops short of it by more than rounding up
            repairs, unless ``allow_failures``. The message carries the
            solver's reason (for SciPy solvers, with its status code and
            iteration count), whether the optimizer moved from its
            starting allocation, and the costs of the best feasible
            allocation found, of the feasible reference, and of the final
            iterate.
        """
        if not isinstance(constraint, ToleranceConstraintProtocol):
            raise TypeError(
                "constraint must satisfy ToleranceConstraintProtocol, got "
                f"{type(constraint).__name__}"
            )
        bkd = self._bkd
        min_nhf = self._est._stat.min_nsamples()
        row_constraint = GroupACVRequirementConstraint(constraint)
        row_constraint.set_estimator(self._est)
        row_constraint.set_min_nhf_samples(min_nhf)

        def excess(npartition_samples_1d: Array) -> float:
            rows = constraint.rows(row_constraint.covariance(npartition_samples_1d))
            return bkd.to_float(bkd.max(rows))

        def report(npartition_samples_1d: Array) -> Array:
            return constraint.value(row_constraint.covariance(npartition_samples_1d))

        return self._solve(
            row_constraint,
            excess,
            report,
            constraint.description(),
            min_nhf,
            init_guess,
            round_nsamples,
            max_cost,
            allow_failures,
        )

    def _solve(
        self,
        constraint: GroupACVRequirementConstraint[Array],
        excess: Callable[[Array], float],
        report: Callable[[Array], Array],
        description: str,
        min_nhf: int,
        init_guess: Optional[Array],
        round_nsamples: bool,
        max_cost: Optional[float],
        allow_failures: bool,
    ) -> GroupACVToleranceResult[Array]:
        """Bracket, solve, and check the answer against the requirement.

        Bracket with a feasible reference, return the floor allocation
        if it already suffices, solve, and check the answer -- relaxed,
        then rounded up -- against the requirement rather than trusting
        the solver's own status. ``excess`` is the requirement's largest
        row at an allocation, met at or below zero; ``report`` its value
        in the units it states.
        """
        bkd = self._bkd
        reference = self._feasible_reference(excess, description, min_nhf)
        if max_cost is None:
            cost_ceiling = 2.0 * bkd.to_float(self._est._estimator_cost(reference))
        else:
            cost_ceiling = max_cost

        floor_allocation = self._uniform_allocation(
            max(float(min_nhf), self._config.resolve_bounds_lb(self._est._stat))
        )
        if excess(floor_allocation) <= 0.0:
            # Every partition at the floor suffices, but not every
            # partition is needed to.
            floor_allocation = self._drop_idle_partitions(
                floor_allocation, floor_allocation, excess, min_nhf
            )
            return self._build_result(
                floor_allocation,
                floor_allocation,
                True,
                "tolerance met at the minimum feasible allocation",
                round_nsamples,
                report,
            )

        n_bounds = raw_bounds(self._est, self._config, cost_ceiling)
        if init_guess is None:
            init_guess = reference[:, None]
        solution = solve_in_variable_space(
            self._cost_objective,
            constraint,
            n_bounds,
            init_guess,
            self._optimizer,
            self._config,
            self._est,
        )
        if not solution.succeeded():
            # Unlike the budget-driven path, the fallback allocation is
            # known to meet the tolerance, so its criterion is a real
            # number rather than an infinity.
            return self._fail(
                reference,
                init_guess[:, 0],
                solution.last_iterate(),
                solution.message(),
                round_nsamples,
                report,
                excess,
                min_nhf,
                allow_failures,
            )

        relaxed = solution.npartition_samples()
        # An optimizer reporting convergence has not necessarily reached
        # a feasible point: a solver whose step computation breaks down
        # can stop while the requirement is still violated and report
        # that as its answer. The guarantee is that a successful result
        # meets the tolerance, so it is checked here rather than assumed
        # from the solver's own status. The comparison carries a
        # relative slack because the solution sits *on* the boundary,
        # where a converged answer lands within rounding of it; without
        # that, an exact test rejects good solutions over a difference
        # of order 1e-13. Genuine breakdowns miss by many orders more.
        if excess(relaxed) > _FEASIBILITY_RTOL:
            return self._fail(
                reference,
                init_guess[:, 0],
                relaxed,
                "optimizer stopped at an allocation that misses the tolerance",
                round_nsamples,
                report,
                excess,
                min_nhf,
                allow_failures,
            )
        if not round_nsamples:
            return self._build_result(
                relaxed, relaxed, True, "", False, report, relaxed
            )

        rounded = self._round_up_to_tolerance(relaxed, min_nhf)
        if excess(rounded) > 0.0:
            return self._fail(
                reference,
                init_guess[:, 0],
                relaxed,
                "tolerance not met after rounding up to integer sample "
                "counts: the relaxed solution missed it by more than a "
                "fractional sample, so the optimizer stopped short of "
                "the accuracy constraint",
                True,
                report,
                excess,
                min_nhf,
                allow_failures,
            )
        rounded = self._drop_idle_partitions(rounded, relaxed, excess, min_nhf)
        return self._build_result(rounded, relaxed, True, "", True, report, relaxed)
