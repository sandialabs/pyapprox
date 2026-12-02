"""Global orthonormal polynomial basis functions.

This module provides orthonormal polynomial bases for various
probability distributions:

Continuous Distributions
------------------------
- Jacobi family: Legendre (uniform), Chebyshev (arcsine)
- Hermite: Gaussian distribution
- Laguerre: Gamma distribution

Discrete Distributions
----------------------
- Krawtchouk: Binomial distribution
- Hahn: Hypergeometric distribution
- Charlier: Poisson distribution
- DiscreteChebyshev: Uniform discrete distribution

Arbitrary Measures
------------------
- DiscreteNumericOrthonormalPolynomial1D: From weighted samples
"""

from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    AffineImageMeasure,
    ContinuousMeasureProtocol,
    ContinuousNumericOrthonormalPolynomial1D,
    GaussLegendreIntegrator,
    IntegratorProtocol,
    PredictorCorrectorRecurrence,
    UnboundedIntegrator,
)
from pyapprox.polynomials.univariate.globalpoly.discrete import (
    CharlierPolynomial1D,
    CharlierRecurrence,
    DiscreteChebyshevPolynomial1D,
    DiscreteChebyshevRecurrence,
    HahnPolynomial1D,
    HahnRecurrence,
    KrawtchoukPolynomial1D,
    KrawtchoukRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.hermite import (
    HermitePolynomial1D,
    HermiteRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    Chebyshev1stKindPolynomial1D,
    Chebyshev2ndKindPolynomial1D,
    JacobiPolynomial1D,
    JacobiRecurrence,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.laguerre import (
    LaguerrePolynomial1D,
    LaguerreRecurrence,
)
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    DiscreteNumericOrthonormalPolynomial1D,
    StieltjesRecurrence,
    WeightedSamplePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    ClenshawCurtisQuadratureRule,
    GaussLobattoQuadratureRule,
    GaussQuadratureRule,
)

__all__ = [
    # Polynomial and recurrence protocol
    "OrthonormalPolynomial1D",
    "RecurrenceProtocol",
    # Jacobi family (continuous)
    "JacobiPolynomial1D",
    "LegendrePolynomial1D",
    "Chebyshev1stKindPolynomial1D",
    "Chebyshev2ndKindPolynomial1D",
    "JacobiRecurrence",
    # Hermite family (continuous)
    "HermitePolynomial1D",
    "HermiteRecurrence",
    # Laguerre family (continuous)
    "LaguerrePolynomial1D",
    "LaguerreRecurrence",
    # Discrete polynomials
    "KrawtchoukPolynomial1D",
    "KrawtchoukRecurrence",
    "HahnPolynomial1D",
    "HahnRecurrence",
    "CharlierPolynomial1D",
    "CharlierRecurrence",
    "DiscreteChebyshevPolynomial1D",
    "DiscreteChebyshevRecurrence",
    # Numeric/arbitrary polynomials
    "DiscreteNumericOrthonormalPolynomial1D",
    "WeightedSamplePolynomial1D",
    "StieltjesRecurrence",
    # Continuous numeric polynomials
    "ContinuousNumericOrthonormalPolynomial1D",
    "ContinuousMeasureProtocol",
    "AffineImageMeasure",
    "PredictorCorrectorRecurrence",
    "IntegratorProtocol",
    "GaussLegendreIntegrator",
    "UnboundedIntegrator",
    # Quadrature
    "GaussQuadratureRule",
    "GaussLobattoQuadratureRule",
    "ClenshawCurtisQuadratureRule",
]
