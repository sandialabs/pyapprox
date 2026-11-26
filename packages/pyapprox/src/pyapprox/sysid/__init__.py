"""Dynamical systems learning: surrogates for ODE right-hand sides."""

from pyapprox.sysid.batched_ode_residual import (
    BatchedBoundODEResidual,
)
from pyapprox.sysid.dataset import SnapshotDataset
from pyapprox.sysid.encoders import (
    IdentityEncoder,
    LinearEncoder,
)
from pyapprox.sysid.fitters import (
    FixedPoissonVariableHamiltonianDerivativeMatchingFitter,
    TrajectoryMatchingFitResult,
    TrajectoryMatchingFitter,
    VariablePoissonFixedHamiltonianDerivativeMatchingFitter,
)
from pyapprox.sysid.losses import (
    DerivativeMatchingLoss,
    TrajectoryMatchingLoss,
)
from pyapprox.sysid.protocols import (
    EncoderProtocol,
    LearnedFunctionProtocol,
)
from pyapprox.sysid.surrogates.fixed_poisson_variable_hamiltonian import (  # noqa: E501
    FixedPoissonVariableHamiltonianSurrogate,
)
from pyapprox.sysid.surrogates.variable_poisson_fixed_hamiltonian import (  # noqa: E501
    VariablePoissonFixedHamiltonianSurrogate,
)

__all__ = [
    "BatchedBoundODEResidual",
    "DerivativeMatchingLoss",
    "EncoderProtocol",
    "FixedPoissonVariableHamiltonianDerivativeMatchingFitter",
    "FixedPoissonVariableHamiltonianSurrogate",
    "IdentityEncoder",
    "LearnedFunctionProtocol",
    "LinearEncoder",
    "SnapshotDataset",
    "TrajectoryMatchingFitResult",
    "TrajectoryMatchingFitter",
    "TrajectoryMatchingLoss",
    "VariablePoissonFixedHamiltonianDerivativeMatchingFitter",
    "VariablePoissonFixedHamiltonianSurrogate",
]
