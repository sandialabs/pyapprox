"""Protocols for linear algebra utilities."""

from typing import Generic, Protocol, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class PivotedFactorizerProtocol(Protocol, Generic[Array]):
    """Protocol for pivoted matrix factorizers."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def factorize(self, npivots: int) -> Tuple[Array, Array]:
        """Factorize matrix with given number of pivots.

        Returns
        -------
        Tuple[Array, Array]
            The L and U factors (for LU) or Q and R factors (for QR).
        """
        ...

    def npivots(self) -> int:
        """Return number of completed pivots."""
        ...

    def pivots(self) -> Array:
        """Return pivot indices."""
        ...

    def success(self) -> bool:
        """Return True if factorization was successful."""
        ...


@runtime_checkable
class IncrementalFactorizerProtocol(Protocol, Generic[Array]):
    """Protocol for incremental pivoted factorization.

    Pivots are rows of the factored matrix; the factorization can be
    advanced, and the matrix extended by rows (candidates) or columns.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def update(self, npivots: int) -> Tuple[Array, Array]:
        """Continue the factorization to ``npivots`` pivots."""
        ...

    def add_rows(self, new_rows: Array) -> None:
        """Append rows. Shape: (nnew, ncols)."""
        ...

    def add_columns(self, new_cols: Array) -> None:
        """Append columns. Shape: (nrows, nnew)."""
        ...

    def npivots(self) -> int:
        """Return number of completed pivots."""
        ...

    def pivots(self) -> Array:
        """Return pivot indices so far."""
        ...
