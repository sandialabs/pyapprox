"""Generic optimizer result satisfying OptimizerResultProtocol."""

from typing import Generic, Never, Optional, Tuple

from typing_extensions import TypeVar

from pyapprox.optimization.iterate import Iterate

V = TypeVar("V")
# Never by default: a result built without multipliers has none.
M_co = TypeVar("M_co", covariant=True, default=Never)


class OptimizerResult(Generic[V, M_co]):
    """Optimizer result for any design space.

    Satisfies ``OptimizerResultProtocol`` without depending on scipy.

    Parameters
    ----------
    optima : V
        Optimal design vector; for backend arrays, shape (nvars, 1).
    fun : float
        Objective value at the optimum.
    success : bool
        Whether the optimizer converged.
    message : str
        Termination message.
    nit : int
        Number of iterations performed.
    multipliers : tuple, optional
        One multiplier block per constraint, in the formulation's order;
        None when the method gives none.
    """

    def __init__(
        self,
        optima: V,
        fun: float,
        success: bool,
        message: str = "",
        nit: int = 0,
        multipliers: Optional[Tuple[M_co, ...]] = None,
    ) -> None:
        self._optima = optima
        self._fun = fun
        self._success = success
        self._message = message
        self._nit = nit
        self._multipliers = multipliers

    def fun(self) -> float:
        return self._fun

    def success(self) -> bool:
        return self._success

    def optima(self) -> V:
        return self._optima

    def message(self) -> str:
        return self._message

    def nit(self) -> int:
        return self._nit

    def multipliers(self) -> Optional[Tuple[M_co, ...]]:
        """One block per constraint, or None when the method gives none."""
        return self._multipliers

    def iterate(self) -> Iterate[V, M_co]:
        """Where the run ended: the start of a following run."""
        return Iterate(self._optima, self._multipliers)

    def __repr__(self) -> str:
        return (
            f"OptimizerResult(fun={self._fun}, success={self._success}, "
            f"nit={self._nit})"
        )
