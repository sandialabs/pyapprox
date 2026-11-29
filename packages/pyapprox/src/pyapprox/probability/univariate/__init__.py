"""
Univariate probability distributions.

This package provides univariate distributions that implement the
MarginalProtocol interface.

Classes
-------
BetaMarginal
    Beta distribution with analytical implementation.
CustomDiscreteMarginal
    Custom discrete distribution from user-provided masses.
DiscreteChebyshevMarginal
    Uniform discrete distribution over equally-spaced points.
GammaMarginal
    Gamma distribution with analytical implementation.
GaussianMarginal
    Gaussian (normal) distribution with analytical implementation.
SASNormalMarginal
    Sinh-arcsinh normal distribution with analytical implementation.
UniformMarginal
    Uniform distribution with analytical implementation.

The SciPy wrappers ScipyContinuousMarginal and ScipyDiscreteMarginal are
imported from their own modules (``.scipy_continuous``, ``.scipy_discrete``),
so importing this package does not load scipy.stats.
"""

from .beta import BetaMarginal
from .discrete import CustomDiscreteMarginal, DiscreteChebyshevMarginal
from .gamma import GammaMarginal
from .gaussian import GaussianMarginal
from .sas_normal import SASNormalMarginal
from .uniform import UniformMarginal

__all__ = [
    "BetaMarginal",
    "CustomDiscreteMarginal",
    "DiscreteChebyshevMarginal",
    "GammaMarginal",
    "GaussianMarginal",
    "SASNormalMarginal",
    "UniformMarginal",
]
