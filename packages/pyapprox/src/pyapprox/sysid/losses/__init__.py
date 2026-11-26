"""Loss functions for dynamical systems learning."""

from pyapprox.sysid.losses.derivative_matching import (
    DerivativeMatchingLoss,
)
from pyapprox.sysid.losses.trajectory_matching import (
    TrajectoryMatchingLoss,
)

__all__ = ["DerivativeMatchingLoss", "TrajectoryMatchingLoss"]
