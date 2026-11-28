"""Minimal stubs for ``pyrol.pyrol.ROL``: the update and exit-status
enumerations, the status-test base class and the run state it is given.

``_AlgorithmState`` stands for the per-problem-type state classes
(``TypeU.AlgorithmState_double_t``, ``TypeB...`` and so on), which share
these attributes; it does not exist at runtime.
"""

from typing import Any, ClassVar, Protocol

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

class _AlgorithmState(Protocol):
    iter: int
    value: float
    statusFlag: EExitStatus
    iterateVec: Vector

class StatusTest_double_t:
    def __init__(self, params: ParameterList) -> None: ...
    def check(self, state: _AlgorithmState) -> bool: ...
