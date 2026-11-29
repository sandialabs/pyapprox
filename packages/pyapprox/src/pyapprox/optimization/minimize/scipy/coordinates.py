"""The NumPy map of a design space of backend columns."""

from typing import Generic

import numpy as np
from numpy.typing import NDArray

from pyapprox.util.backends.protocols import Array, Backend


class BackendCoordinates(Generic[Array]):
    """Backend columns of shape ``(nvars, 1)`` as SciPy's 1-D float64
    vectors.

    Columns built from NumPy are copies, so they never change when SciPy
    reuses its buffers, and take the backend's configured dtype and
    device. Not differentiable through: SciPy sees plain floats.

    Parameters
    ----------
    bkd : Backend
        The backend of the design space.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def to_numpy(self, x: Array) -> NDArray[np.float64]:
        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError(f"x must have shape (nvars, 1), got {tuple(x.shape)}")
        return np.asarray(self._bkd.to_numpy(x[:, 0]), dtype=np.float64)

    def from_numpy(self, a: NDArray[np.float64]) -> Array:
        if a.ndim != 1:
            raise ValueError(f"a must be 1-D, got shape {a.shape}")
        # SciPy reuses its iterate buffer, and asarray may share memory with
        # it (NumPy returns it, torch.as_tensor aliases it): copy first. The
        # result takes the configured dtype: SciPy does not always pass
        # floats (trust-constr probes its Hessian with an int8 vector), and
        # asarray keeps a NumPy array's own dtype, which a single-precision
        # or MPS backend cannot hold as float64.
        return self._bkd.asarray(
            np.array(a[:, None], copy=True), dtype=self._bkd.real_dtype()
        )

    def scalar_to_float(self, a: Array) -> float:
        return self._bkd.to_float(a[0, 0])
