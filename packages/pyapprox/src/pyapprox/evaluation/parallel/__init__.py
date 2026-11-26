"""Parallel execution capabilities for pyapprox.

This module provides:
- ParallelConfig: Configuration for parallel execution
- make_parallel: Factory to wrap functions with parallel batch methods
- ParallelFunctionWrapper: Wrapper class for parallel batch methods
- JoblibBackend: Parallel backend using joblib
- FuturesBackend: Parallel backend using concurrent.futures (stdlib)
- MpireBackend: Parallel backend using mpire
- SequentialBackend: Non-parallel backend for debugging
- ParallelBackendProtocol: Protocol for parallel backends
- BatchSplitter: Utilities for splitting/combining batches
- TensorTransfer: Utilities for numpy/tensor conversion

Examples
--------
>>> from pyapprox.evaluation.parallel import make_parallel
>>> # Wrap a function with parallel support
>>> parallel_func = make_parallel(my_func, backend="joblib_processes", n_jobs=4)
>>> jacobians = parallel_func.derivatives().jacobian_batch(samples)

>>> # Or configure the backend explicitly
>>> from pyapprox.evaluation.parallel import ParallelConfig
>>> config = ParallelConfig(backend="mpire", n_jobs=4)
>>> parallel_func = ParallelFunctionWrapper(my_func, config)
>>> jacobians = parallel_func.derivatives().jacobian_batch(samples)
"""

from pyapprox.evaluation.parallel.batch_utils import BatchSplitter
from pyapprox.evaluation.parallel.config import (
    ParallelConfig,
    SequentialBackend,
)
from pyapprox.evaluation.parallel.factory import (
    ParallelFunctionWrapper,
    make_parallel,
)
from pyapprox.evaluation.parallel.futures_backend import FuturesBackend
from pyapprox.evaluation.parallel.joblib_backend import JoblibBackend
from pyapprox.evaluation.parallel.mpire_backend import MpireBackend
from pyapprox.evaluation.parallel.protocols import (
    ParallelBackendProtocol,
)
from pyapprox.evaluation.parallel.tensor_utils import TensorTransfer

__all__ = [
    # Configuration
    "ParallelConfig",
    # Factory
    "make_parallel",
    "ParallelFunctionWrapper",
    # Backends
    "FuturesBackend",
    "JoblibBackend",
    "MpireBackend",
    "SequentialBackend",
    # Protocols
    "ParallelBackendProtocol",
    # Utilities
    "BatchSplitter",
    "TensorTransfer",
]
