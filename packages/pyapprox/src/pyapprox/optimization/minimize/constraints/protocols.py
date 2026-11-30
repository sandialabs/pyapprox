"""Constraint protocols the optimizers accept in a formulation.

``NonlinearConstraintProtocol`` lives at its canonical location,
``pyapprox.functions.protocols.objective`` (evaluation, bounds,
and a ``derivatives()`` accessor — capability travels in the bundle,
never as protocol tiers); it is imported here only to build
``SequenceOfConstraintProtocols``. Import it from the canonical module.
"""

from typing import (
    Generic,
    Protocol,
    Sequence,
    Union,
    runtime_checkable,
)

from pyapprox.functions.protocols.constraint import (
    NonlinearConstraintProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend

__all__ = [
    "LinearConstraintProtocol",
    "SequenceOfConstraintProtocols",
]


@runtime_checkable
class LinearConstraintProtocol(Protocol, Generic[Array]):
    """``lb <= A x <= ub``: ``A`` of shape (nconstraints, nvars), ``lb``
    and ``ub`` of shape (nconstraints,), infinite where a side is open.
    The optimizers treat anything satisfying this as linear."""

    def A(self) -> Array: ...

    def lb(self) -> Array: ...

    def ub(self) -> Array: ...

    def bkd(self) -> Backend[Array]: ...


SequenceOfConstraintProtocols = Sequence[
    Union[
        NonlinearConstraintProtocol[Array],
        LinearConstraintProtocol[Array],
    ]
]
