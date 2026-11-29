"""
Inverse problems module for pyapprox.

This module provides tools for Bayesian inverse problems including:
- Conjugate prior solvers for exact posterior computation
- Laplace approximation for nonlinear models
- Gaussian pushforward for uncertainty propagation
- Log unnormalized posterior for MAP estimation and MCMC
- MCMC samplers (Metropolis-Hastings, HMC)
- Gaussian Bayesian networks
- Variational inference

Import from the subpackages' leaf modules; this package re-exports
nothing, so importing one subpackage does not import the others (the
Bayesian networks import networkx).

Subpackages
-----------
protocols
    Core interfaces for inverse problem components.
conjugate
    Conjugate prior solvers (Gaussian, Beta, Dirichlet).
laplace
    True Laplace approximation for nonlinear models.
pushforward
    Gaussian pushforward through linear models.
posterior
    Log unnormalized posterior utilities.
sampling
    MCMC samplers.
bayesnet
    Gaussian Bayesian networks.
variational
    Variational inference.

Examples
--------
>>> import numpy as np
>>> from pyapprox.util.backends.numpy import NumpyBkd
>>> from pyapprox.inverse.conjugate.gaussian import (
...     DenseGaussianConjugatePosterior,
... )

Solve a linear inverse problem with Gaussian conjugate prior:

>>> bkd = NumpyBkd()
>>> # Define linear observation model y = A @ x + noise
>>> A = np.array([[1.0, 0.5], [0.5, 1.0], [1.0, 1.0]])
>>> prior_mean = np.zeros((2, 1))
>>> prior_cov = np.eye(2)
>>> noise_cov = 0.1 * np.eye(3)
>>> solver = DenseGaussianConjugatePosterior(
...     A, prior_mean, prior_cov, noise_cov, bkd
... )
>>> observations = np.array([[1.0], [1.5], [2.0]])
>>> solver.compute(observations)
>>> posterior_mean = solver.posterior_mean()
"""
