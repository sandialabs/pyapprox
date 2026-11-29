"""Minimal stubs for ``pyrol.pyrol.ROL``: the update and exit-status
enumerations, the status-test base class and the run state it is given,
the elementwise function bases with a few concrete functions, and the C++
``StdVector`` the solvers give ROL.

``_AlgorithmState`` stands for the per-problem-type state classes
(``TypeU.AlgorithmState_double_t``, ``TypeB...`` and so on), which share
these attributes; it does not exist at runtime.
"""

from collections.abc import Buffer
from typing import Any, ClassVar, Protocol

from numpy import float64
from numpy.typing import NDArray
from pyrol import ParameterList, Vector

def __getattr__(name: str) -> Any: ...

class UpdateType:
    Initial: ClassVar[UpdateType]
    Accept: ClassVar[UpdateType]
    Revert: ClassVar[UpdateType]
    Trial: ClassVar[UpdateType]
    Temp: ClassVar[UpdateType]
    name: str

class EExitStatus:
    EXITSTATUS_CONVERGED: ClassVar[EExitStatus]
    EXITSTATUS_MAXITER: ClassVar[EExitStatus]
    EXITSTATUS_STEPTOL: ClassVar[EExitStatus]
    EXITSTATUS_NAN: ClassVar[EExitStatus]
    EXITSTATUS_USERDEFINED: ClassVar[EExitStatus]
    name: str

def EExitStatusToString(status: EExitStatus) -> str: ...

class Elementwise:
    class EReductionType: ...
    REDUCE_MIN: ClassVar[Elementwise.EReductionType]
    REDUCE_MAX: ClassVar[Elementwise.EReductionType]
    REDUCE_SUM: ClassVar[Elementwise.EReductionType]
    REDUCE_AND: ClassVar[Elementwise.EReductionType]
    REDUCE_BOR: ClassVar[Elementwise.EReductionType]

    class UnaryFunction_double_t:
        def apply(self, x: float) -> float: ...

    class BinaryFunction_double_t:
        def apply(self, x: float, y: float) -> float: ...

    class ReductionOp_double_t:
        def reductionType(self) -> Elementwise.EReductionType: ...

    class AbsoluteValue_double_t(UnaryFunction_double_t):
        def __init__(self) -> None: ...

    class Sign_double_t(UnaryFunction_double_t):
        def __init__(self) -> None: ...

    class Max_double_t(BinaryFunction_double_t):
        def __init__(self) -> None: ...

    class Min_double_t(BinaryFunction_double_t):
        def __init__(self) -> None: ...

    class Multiply_double_t(BinaryFunction_double_t):
        def __init__(self) -> None: ...

    class ReductionMin_double_t(ReductionOp_double_t):
        def __init__(self) -> None: ...

    class ReductionMax_double_t(ReductionOp_double_t):
        def __init__(self) -> None: ...

    class ReductionSum_double_t(ReductionOp_double_t):
        def __init__(self) -> None: ...

class StdVector_double_double_t:
    """ROL's C++ vector over a ``std::vector<double>``, built from a 1-D
    float64 array. ``getVector`` returns a buffer over its C++ memory.
    (At runtime it derives from ROL's vector base, as ``pyrol.Vector``
    does; the stubs leave that base undeclared.)"""

    def __init__(self, values: NDArray[float64]) -> None: ...
    def getVector(self) -> Buffer: ...
    def dimension(self) -> int: ...
    def clone(self) -> StdVector_double_double_t: ...
    def dual(self) -> StdVector_double_double_t: ...
    def applyUnary(self, f: Elementwise.UnaryFunction_double_t) -> None: ...
    def applyBinary(
        self, f: Elementwise.BinaryFunction_double_t, x: StdVector_double_double_t
    ) -> None: ...
    def reduce(self, r: Elementwise.ReductionOp_double_t) -> float: ...

class _AlgorithmState(Protocol):
    iter: int
    value: float
    statusFlag: EExitStatus
    iterateVec: Vector

class StatusTest_double_t:
    def __init__(self, params: ParameterList) -> None: ...
    def check(self, state: _AlgorithmState) -> bool: ...
