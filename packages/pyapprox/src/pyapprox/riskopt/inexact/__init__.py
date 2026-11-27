"""Inexact gradient support for ROL trust-region optimization.

Provides strategies that map ROL's adaptive tolerance to sample counts
or quadrature levels, enabling cost-efficient gradient evaluation in
early optimization iterations.
"""

from pyapprox.riskopt.inexact.fixed import (
    FixedSampleStrategy,
)
from pyapprox.riskopt.inexact.monte_carlo import (
    MonteCarloSAAStrategy,
)
from pyapprox.riskopt.inexact.protocols import (
    InexactEvaluable,
    InexactGradientStrategyProtocol,
)
from pyapprox.riskopt.inexact.qmc import (
    QMCSAAStrategy,
)
from pyapprox.riskopt.inexact.quadrature import (
    QuadratureStrategy,
)
from pyapprox.riskopt.inexact.wrapper import (
    InexactWrapper,
)

__all__ = [
    "FixedSampleStrategy",
    "InexactEvaluable",
    "InexactGradientStrategyProtocol",
    "InexactWrapper",
    "MonteCarloSAAStrategy",
    "QMCSAAStrategy",
    "QuadratureStrategy",
]
