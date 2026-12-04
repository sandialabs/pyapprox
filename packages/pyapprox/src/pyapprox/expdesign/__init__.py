# TODO: Should we provide examples here. If we are going to
# provide examples here we should include example using local
# OED. Should we split module into two submodules, local
# (frequentist oed and Bayesian OED or even further, local,
# Bayes oed for params (currently we only support KL but we will
# add additional classes in the future), and bayes oed for
# prediction?

"""
Experimental Design module for pyapprox.

This module provides optimal experimental design (OED) functionality,
including:
- KL-OED: Expected information gain (KL divergence) based designs
- Prediction OED: Designs that minimize expected deviation in predictions
- Local OED: Classical optimal designs for linear regression (D, A, C, I, G, R-optimal)

Example
-------
Basic KL-OED workflow:

    >>> from pyapprox.expdesign import (
    ...     GaussianOEDInnerLoopLikelihood,
    ...     KLOEDObjective,
    ...     RelaxedKLOEDSolver,
    ... )
    >>> from pyapprox.optimization.minimize.scipy.coordinates import (
    ...     BackendCoordinates,
    ... )
    >>> from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ...     ScipyTrustConstr,
    ... )
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> import numpy as np
    >>>
    >>> bkd = NumpyBkd()
    >>> nobs, ninner, nouter = 4, 50, 50
    >>>
    >>> # Define noise model
    >>> noise_variances = bkd.asarray([0.1, 0.15, 0.2, 0.12])
    >>>
    >>> # Model outputs (from forward model evaluations)
    >>> outer_shapes = bkd.asarray(np.random.randn(nobs, nouter))
    >>> inner_shapes = bkd.asarray(np.random.randn(nobs, ninner))
    >>> latent_samples = bkd.asarray(np.random.randn(nobs, nouter))
    >>>
    >>> # Create objective
    >>> likelihood = GaussianOEDInnerLoopLikelihood(noise_variances, bkd)
    >>> objective = KLOEDObjective(
    ...     likelihood, outer_shapes, latent_samples, inner_shapes,
    ...     None, None, bkd
    ... )
    >>>
    >>> # Optimize
    >>> optimizer = ScipyTrustConstr(BackendCoordinates(bkd), maxiter=100)
    >>> solver = RelaxedKLOEDSolver(objective, optimizer=optimizer)
    >>> optimal_weights, eig = solver.solve()

Basic Prediction OED workflow:

    >>> from pyapprox.expdesign import create_prediction_oed_objective
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> import numpy as np
    >>>
    >>> bkd = NumpyBkd()
    >>> nobs, ninner, nouter, npred = 3, 20, 10, 2
    >>>
    >>> noise_variances = bkd.asarray([0.1, 0.15, 0.2])
    >>> outer_shapes = bkd.asarray(np.random.randn(nobs, nouter))
    >>> inner_shapes = bkd.asarray(np.random.randn(nobs, ninner))
    >>> latent_samples = bkd.asarray(np.random.randn(nobs, nouter))
    >>> qoi_vals = bkd.asarray(np.random.randn(ninner, npred))
    >>>
    >>> objective = create_prediction_oed_objective(
    ...     noise_variances, outer_shapes, inner_shapes,
    ...     latent_samples, qoi_vals, bkd,
    ...     deviation_type="stdev", risk_type="mean"
    ... )

Submodules
----------
protocols
    Protocol definitions for OED components.
likelihood
    OED-specific likelihood wrappers.
evidence
    Evidence computation for Bayesian OED.
objective
    OED objective functions (KL-OED, Prediction OED).
deviation
    Deviation measures for prediction OED (StdDev, Entropic, AVaR).
statistics
    Sample statistics for prediction OED (Mean, Variance, etc.).
quadrature
    Quadrature samplers for expectation computation.
solver
    OED optimization solvers.
local
    Local OED for linear regression (D, A, C, I, G, R-optimal criteria).
"""

# The Bayesian OED main names, each from its leaf module. Local OED
# (pyapprox.expdesign.local.*), the conjugate-Gaussian analytical
# benchmarks (pyapprox.expdesign.analytical.*), the sample statistics
# (pyapprox.risk.*) and the Halton/Sobol samplers
# (pyapprox.quadrature.sampling.*) are imported from their own modules.
from .data.generator import OEDDataGenerator
from .data.manager import OEDDataManager
from .deviation.avar import AVaRDeviationMeasure
from .deviation.base import DeviationMeasure
from .deviation.entropic import EntropicDeviationMeasure
from .deviation.standard_deviation import StandardDeviationMeasure
from .evidence.evidence import Evidence, LogEvidence
from .likelihood.gaussian import (
    GaussianOEDInnerLoopLikelihood,
    GaussianOEDOuterLoopLikelihood,
)
from .objective.d_optimal_linear import DOptimalLinearModelObjective
from .objective.kl_factory import (
    create_kl_oed_objective,
    create_kl_oed_objective_from_data,
)
from .objective.kl_objective import KLOEDObjective
from .objective.prediction_factory import (
    create_deviation_measure,
    create_prediction_oed_objective,
    create_risk_measure,
)
from .objective.prediction_objective import PredictionOEDObjective
from .quadrature.gaussian import GaussianQuadratureSampler
from .quadrature.monte_carlo import MonteCarloSampler
from .quadrature.oed import OEDQuadratureSampler
from .solver.brute_force import BruteForceKLOEDSolver
from .solver.convenience import solve_kl_oed, solve_prediction_oed
from .solver.relaxed import (
    RelaxedKLOEDSolver,
    RelaxedOEDConfig,
    RelaxedOEDSolver,
)

__all__ = [
    # Likelihood
    "GaussianOEDOuterLoopLikelihood",
    "GaussianOEDInnerLoopLikelihood",
    # Evidence
    "Evidence",
    "LogEvidence",
    # Objectives
    "KLOEDObjective",
    "PredictionOEDObjective",
    "DOptimalLinearModelObjective",
    # Deviation measures
    "DeviationMeasure",
    "StandardDeviationMeasure",
    "EntropicDeviationMeasure",
    "AVaRDeviationMeasure",
    # Quadrature samplers
    "MonteCarloSampler",
    "GaussianQuadratureSampler",
    "OEDQuadratureSampler",
    # Solvers
    "RelaxedOEDSolver",
    "RelaxedKLOEDSolver",
    "RelaxedOEDConfig",
    "BruteForceKLOEDSolver",
    # KL-OED convenience functions
    "create_kl_oed_objective",
    "create_kl_oed_objective_from_data",
    "solve_kl_oed",
    # Prediction OED convenience functions (solver)
    "solve_prediction_oed",
    # Prediction OED convenience functions
    "create_deviation_measure",
    "create_risk_measure",
    "create_prediction_oed_objective",
    # Data generation and management
    "OEDDataGenerator",
    "OEDDataManager",
]
