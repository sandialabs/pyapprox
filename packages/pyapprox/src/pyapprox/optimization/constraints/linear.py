from typing import Generic

from pyapprox.util.backends.protocols import Array, Backend


class PyApproxLinearConstraint(Generic[Array]):
    """
    The linear constraint ``lb <= A x <= ub`` on backend arrays; satisfies
    ``LinearConstraintProtocol``.

    Parameters
    ----------
    A : Array
        Coefficient matrix, shape (nconstraints, nvars).
    lb : Array
        Lower bounds, shape (nconstraints,); -inf where open.
    ub : Array
        Upper bounds, shape (nconstraints,); inf where open.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, A: Array, lb: Array, ub: Array, bkd: Backend[Array]):
        self._bkd = bkd
        self._A = A
        self._lb = lb
        self._ub = ub

    def A(self) -> Array:
        """
        Get the coefficient matrix.

        Returns
        -------
        Array
            Coefficient matrix for the linear constraint.
        """
        return self._A

    def lb(self) -> Array:
        """
        Get the lower bounds.

        Returns
        -------
        Array
            Lower bounds for the constraint.
        """
        return self._lb

    def ub(self) -> Array:
        """
        Get the upper bounds.

        Returns
        -------
        Array
            Upper bounds for the constraint.
        """
        return self._ub

    def bkd(self) -> Backend[Array]:
        """
        Get the backend used for computations.

        Returns
        -------
        Backend[Array]
            Backend used for computations.
        """
        return self._bkd

    def __repr__(self) -> str:
        """
        Return a detailed string representation of the PyApproxLinearConstraint
        object.

        Returns
        -------
        str
            String representation of the object.
        """
        return "{0}(nrows={1}, ncols={2})".format(
            self.__class__.__name__, self._A.shape[0], self._A.shape[1]
        )
