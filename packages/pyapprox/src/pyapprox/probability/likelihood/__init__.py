"""
Likelihood functions module.

This module provides likelihood functions for Bayesian inference
and optimal experimental design.

Classes
-------
GaussianLogLikelihood
    Gaussian likelihood with noise covariance operator.
DiagonalGaussianLogLikelihood
    Gaussian likelihood with diagonal (independent) noise.
MultiExperimentLogLikelihood
    Sum of log-likelihoods across multiple experiments.
ChunkedVectorizedLogLikelihood
    Any vectorized likelihood evaluated over chunks of observations
    through an injected (possibly parallel) mapper.
"""

from .chunked import ChunkedVectorizedLogLikelihood
from .gaussian import (
    DiagonalGaussianLogLikelihood,
    GaussianLogLikelihood,
    MultiExperimentLogLikelihood,
)
from .model_based import ModelBasedLogLikelihood

__all__ = [
    "GaussianLogLikelihood",
    "DiagonalGaussianLogLikelihood",
    "MultiExperimentLogLikelihood",
    "ModelBasedLogLikelihood",
    "ChunkedVectorizedLogLikelihood",
]
