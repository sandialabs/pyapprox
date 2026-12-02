"""Univariate basis functions for affine surrogates.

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

Only protocols and classes are re-exported here, from their leaf
modules; functions (the recurrence functions, polynomial evaluation,
Lagrange formulas) are imported from their modules.
"""

from pyapprox.polynomials.univariate.bspline import (
    BSpline1D,
    HierarchicalBSpline1D,
)
from pyapprox.polynomials.univariate.globalpoly.continuous_numeric import (
    ContinuousNumericOrthonormalPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.discrete import (
    CharlierPolynomial1D,
    DiscreteChebyshevPolynomial1D,
    HahnPolynomial1D,
    KrawtchoukPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.hermite import HermitePolynomial1D
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    Chebyshev1stKindPolynomial1D,
    Chebyshev2ndKindPolynomial1D,
    JacobiPolynomial1D,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.laguerre import (
    LaguerrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.numeric import (
    DiscreteNumericOrthonormalPolynomial1D,
    WeightedSamplePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    RecurrenceProtocol,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    GaussLobattoQuadratureRule,
    GaussQuadratureRule,
)
from pyapprox.polynomials.univariate.lagrange import LagrangeBasis1D
from pyapprox.polynomials.univariate.monomial import (
    MonomialBasis1D,
)
from pyapprox.polynomials.univariate.piecewisepoly.cubic import PiecewiseCubic
from pyapprox.polynomials.univariate.piecewisepoly.left_constant import (
    PiecewiseConstantLeft,
)
from pyapprox.polynomials.univariate.piecewisepoly.linear import PiecewiseLinear
from pyapprox.polynomials.univariate.piecewisepoly.mid_constant import (
    PiecewiseConstantMidpoint,
)
from pyapprox.polynomials.univariate.piecewisepoly.protocols import (
    PiecewisePolynomialProtocol,
)
from pyapprox.polynomials.univariate.piecewisepoly.quadratic import (
    PiecewiseQuadratic,
)
from pyapprox.polynomials.univariate.piecewisepoly.right_constant import (
    PiecewiseConstantRight,
)

# Physical-domain basis wrappers
from pyapprox.polynomials.univariate.transformed import (
    NativeBasis1D,
    TransformedBasis1D,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    IdentityTransform1D,
    UnboundedAffineTransform1D,
    Univariate1DTransformProtocol,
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
    # Hermite family (continuous)
    "HermitePolynomial1D",
    # Laguerre family (continuous)
    "LaguerrePolynomial1D",
    # Discrete polynomials
    "KrawtchoukPolynomial1D",
    "HahnPolynomial1D",
    "CharlierPolynomial1D",
    "DiscreteChebyshevPolynomial1D",
    # Numeric/arbitrary polynomials
    "DiscreteNumericOrthonormalPolynomial1D",
    "WeightedSamplePolynomial1D",
    "ContinuousNumericOrthonormalPolynomial1D",
    # Quadrature
    "GaussQuadratureRule",
    "GaussLobattoQuadratureRule",
    # Physical-domain basis wrappers
    "TransformedBasis1D",
    "NativeBasis1D",
    # B-splines
    "BSpline1D",
    "HierarchicalBSpline1D",
    # Lagrange basis
    "LagrangeBasis1D",
    # Monomial basis
    "MonomialBasis1D",
    # Domain transforms
    "Univariate1DTransformProtocol",
    "IdentityTransform1D",
    "BoundedAffineTransform1D",
    "UnboundedAffineTransform1D",
    # Piecewise polynomials
    "PiecewiseLinear",
    "PiecewiseQuadratic",
    "PiecewiseCubic",
    "PiecewiseConstantLeft",
    "PiecewiseConstantRight",
    "PiecewiseConstantMidpoint",
    "PiecewisePolynomialProtocol",
]
