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
    BoundedContinuousNumericOrthonormalPolynomial1D,
    ContinuousNumericOrthonormalPolynomial1D,
    GaussLegendreIntegrator,
    PredictorCorrector,
    UnboundedContinuousNumericOrthonormalPolynomial1D,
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
    charlier_recurrence,
    discrete_chebyshev_recurrence,
    hahn_recurrence,
    krawtchouk_recurrence,
)
from pyapprox.polynomials.univariate.globalpoly.hermite import (
    HermitePolynomial1D,
    HermiteRecurrence,
    hermite_recurrence,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    Chebyshev1stKindPolynomial1D,
    Chebyshev2ndKindPolynomial1D,
    JacobiPolynomial1D,
    JacobiRecurrence,
    LegendrePolynomial1D,
    jacobi_recurrence,
)
from pyapprox.polynomials.univariate.globalpoly.laguerre import (
    LaguerrePolynomial1D,
    LaguerreRecurrence,
    laguerre_recurrence,
)
from pyapprox.polynomials.univariate.globalpoly.monomial_conversion import (
    convert_orthonormal_to_monomials_1d,
)
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    DiscreteNumericOrthonormalPolynomial1D,
    WeightedSamplePolynomial1D,
    lanczos_recursion,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
    evaluate_orthonormal_polynomial_1d,
    evaluate_orthonormal_polynomial_derivatives_1d,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    ClenshawCurtisQuadratureRule,
    GaussLobattoQuadratureRule,
    GaussQuadratureRule,
)

__all__ = [
    # Polynomial, recurrence protocol and functions
    "OrthonormalPolynomial1D",
    "RecurrenceProtocol",
    "evaluate_orthonormal_polynomial_1d",
    "evaluate_orthonormal_polynomial_derivatives_1d",
    # Jacobi family (continuous)
    "JacobiPolynomial1D",
    "LegendrePolynomial1D",
    "Chebyshev1stKindPolynomial1D",
    "Chebyshev2ndKindPolynomial1D",
    "JacobiRecurrence",
    "jacobi_recurrence",
    # Hermite family (continuous)
    "HermitePolynomial1D",
    "HermiteRecurrence",
    "hermite_recurrence",
    # Laguerre family (continuous)
    "LaguerrePolynomial1D",
    "LaguerreRecurrence",
    "laguerre_recurrence",
    # Discrete polynomials
    "KrawtchoukPolynomial1D",
    "KrawtchoukRecurrence",
    "krawtchouk_recurrence",
    "HahnPolynomial1D",
    "HahnRecurrence",
    "hahn_recurrence",
    "CharlierPolynomial1D",
    "CharlierRecurrence",
    "charlier_recurrence",
    "DiscreteChebyshevPolynomial1D",
    "DiscreteChebyshevRecurrence",
    "discrete_chebyshev_recurrence",
    # Numeric/arbitrary polynomials
    "DiscreteNumericOrthonormalPolynomial1D",
    "WeightedSamplePolynomial1D",
    "lanczos_recursion",
    # Continuous numeric polynomials
    "BoundedContinuousNumericOrthonormalPolynomial1D",
    "UnboundedContinuousNumericOrthonormalPolynomial1D",
    "ContinuousNumericOrthonormalPolynomial1D",
    "PredictorCorrector",
    "GaussLegendreIntegrator",
    # Quadrature
    "GaussQuadratureRule",
    "GaussLobattoQuadratureRule",
    "ClenshawCurtisQuadratureRule",
    # Monomial conversion
    "convert_orthonormal_to_monomials_1d",
]
