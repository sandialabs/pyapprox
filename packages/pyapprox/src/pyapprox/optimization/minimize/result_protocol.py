from typing import Generic, Protocol, runtime_checkable

from pyapprox.util.backends.protocols import Array_co


@runtime_checkable
class OptimizerResultProtocol(Generic[Array_co], Protocol):
    """
    What callers read from an optimizer's result: the minimum value,
    success status, solution vector (optima) and termination message.
    """

    def fun(self) -> float:
        """
        Get the minimum value of the objective function.

        Returns
        -------
        float
            Minimum value of the objective function.
        """
        ...

    def success(self) -> bool:
        """
        Get the success status of the optimization.

        Returns
        -------
        bool
            True if the optimization was successful, False otherwise.
        """
        ...

    def optima(self) -> Array_co:
        """
        Get the solution vector (optimal values of decision variables).

        Returns
        -------
        Array
            Solution vector, shape (nvars, 1).
        """
        ...

    def message(self) -> str:
        """
        Get the termination message from the optimizer.

        Returns
        -------
        str
            Description of the termination reason.
        """
        ...
