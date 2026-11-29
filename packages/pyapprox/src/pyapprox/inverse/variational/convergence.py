"""VI convergence monitor and optimizer integration.

Provides VIConvergenceMonitor for tracking optimization progress and
running convergence checks, and VIConvergenceStopTest, the stop test
through which any optimizer taking one ends a fit early.
"""

from typing import Generic, List, Optional

from pyapprox.inverse.variational.convergence_protocols import (
    ConvergenceCheckProtocol,
    ConvergenceCheckResult,
)
from pyapprox.optimization.minimize.iteration import IterationInfo
from pyapprox.util.backends.protocols import Array


class VIConvergenceMonitor(Generic[Array]):
    """Tracks ELBO history and runs convergence checks periodically.

    Records ELBO values each iteration and periodically runs a
    convergence check to determine whether early stopping is warranted.

    Parameters
    ----------
    convergence_check : ConvergenceCheckProtocol[Array]
        The diagnostic check to run.
    check_every : int
        Run the diagnostic every ``check_every`` iterations.
    min_iterations : int
        Minimum iterations before allowing early stopping.
    """

    def __init__(
        self,
        convergence_check: ConvergenceCheckProtocol[Array],
        check_every: int = 10,
        min_iterations: int = 20,
    ) -> None:
        self._check = convergence_check
        self._check_every = check_every
        self._min_iterations = min_iterations
        self._elbo_history: List[float] = []
        self._check_history: List[ConvergenceCheckResult] = []
        self._triggered = False
        self._last_result: Optional[ConvergenceCheckResult] = None
        self._iteration = 0

    def record_iteration(self, params: Array, elbo: float) -> None:
        """Record an ELBO value for the current iteration.

        Parameters
        ----------
        params : Array
            Current variational parameters (not stored, for API
            consistency).
        elbo : float
            Current ELBO value (positive = better).
        """
        self._elbo_history.append(elbo)
        self._iteration += 1

    def recent_improvement(self) -> float:
        """Compute recent ELBO improvement.

        Returns the difference between the latest ELBO and the ELBO
        ``check_every`` iterations ago. Positive means improving.

        Returns
        -------
        float
            Recent ELBO improvement.
        """
        if len(self._elbo_history) < 2:
            return float("inf")
        lookback = min(self._check_every, len(self._elbo_history) - 1)
        return self._elbo_history[-1] - self._elbo_history[-1 - lookback]

    def should_check(self) -> bool:
        """Whether it's time to run a convergence check.

        Returns
        -------
        bool
            True if enough iterations have passed.
        """
        return (
            self._iteration >= self._min_iterations
            and self._iteration % self._check_every == 0
        )

    def run_check(self, params: Array) -> ConvergenceCheckResult:
        """Run the convergence diagnostic.

        Parameters
        ----------
        params : Array
            Current variational parameters, shape ``(nvars, 1)``.

        Returns
        -------
        ConvergenceCheckResult
        """
        improvement = self.recent_improvement()
        result = self._check.check(params, improvement)
        self._check_history.append(result)
        self._last_result = result
        if result.should_stop:
            self._triggered = True
        return result

    # TODO: Pyapprox uses member functions not properties for access
    # to private variables. Fix
    @property
    def triggered(self) -> bool:
        """Whether early stopping has been triggered."""
        return self._triggered

    @property
    def check_history(self) -> List[ConvergenceCheckResult]:
        """List of all check results."""
        return self._check_history

    @property
    def last_result(self) -> Optional[ConvergenceCheckResult]:
        """Most recent check result, or None if no checks run."""
        return self._last_result

    @property
    def elbo_history(self) -> List[float]:
        """List of recorded ELBO values."""
        return self._elbo_history


class VIConvergenceStopTest(Generic[Array]):
    """A stop test (``StopTestProtocol``) driven by a VIConvergenceMonitor.

    After each iteration it records the ELBO (the negated objective value)
    with the monitor, runs the monitor's check when it is due, and says
    stop once the monitor has triggered. Pass it as ``stop`` to any
    optimizer that takes one, or to ``VariationalFitter.fit``.

    Parameters
    ----------
    monitor : VIConvergenceMonitor[Array]
        The convergence monitor.
    """

    def __init__(self, monitor: VIConvergenceMonitor[Array]) -> None:
        self._monitor = monitor

    def __call__(self, info: IterationInfo[Array]) -> bool:
        """Record the iteration; True once the monitor has triggered.

        Raises
        ------
        ValueError
            If the optimizer reported no iterate or no value.
        """
        if info.x is None or info.value is None:
            raise ValueError(
                "the VI stop test needs each iteration's iterate and value; "
                f"iteration {info.nit} reported "
                f"x={'none' if info.x is None else 'given'}, value={info.value}"
            )
        self._monitor.record_iteration(info.x, -info.value)
        if self._monitor.should_check():
            self._monitor.run_check(info.x)
        return self._monitor.triggered
