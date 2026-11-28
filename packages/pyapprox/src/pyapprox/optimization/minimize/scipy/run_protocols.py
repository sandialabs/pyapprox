"""What the SciPy adapters are given: the NumPy map of the design space,
and the constraints they accept."""

from typing import Protocol, TypeVar, Union, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.util.backends.protocols import Array

V = TypeVar("V")
A_contra = TypeVar("A_contra", contravariant=True)


@runtime_checkable
class NumpyCoordinatesProtocol(Protocol[V, A_contra]):
    """The one conversion between a design space and SciPy's NumPy
    vectors. ``A_contra`` is the space's scalar type."""

    def to_numpy(self, x: V) -> NDArray[np.float64]:
        """One column of the design space as a 1-D float64 array."""
        ...

    def from_numpy(self, a: NDArray[np.float64]) -> V:
        """A 1-D array as one column of the design space."""
        ...

    def scalar_to_float(self, a: A_contra) -> float:
        """A scalar of the design space as a Python float."""
        ...


ScipyConstraint = Union[
    NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]
]
"""A constraint the SciPy adapters accept: today's backend-array
constraints, linear or nonlinear."""
