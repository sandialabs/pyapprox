"""
Constructors for KL-divergence (expected information gain) OED objectives.

``create_kl_oed_objective`` draws the outer and inner quadrature with the
sampling strategies it is given and evaluates the forward model on them;
``create_kl_oed_objective_from_data`` builds the objective from
precomputed model outputs. Any forward model satisfying FunctionProtocol
works, linear or nonlinear. Prediction OED objectives are built in
``prediction_factory``.
"""

from typing import List, Optional

from pyapprox.expdesign.likelihood import GaussianOEDInnerLoopLikelihood
from pyapprox.expdesign.objective.kl_objective import KLOEDObjective
from pyapprox.expdesign.quadrature.strategies import GaussStrategy, SamplerStrategy
from pyapprox.functions.protocols.function import FunctionProtocol
from pyapprox.probability.joint.independent import IndependentJoint
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.util.backends.protocols import Array, Backend


def create_kl_oed_objective(
    prior: IndependentJoint[Array],
    forward_model: FunctionProtocol[Array],
    noise_variances: Array,
    bkd: Backend[Array],
    outer_strategy: Optional[SamplerStrategy[Array]] = None,
    inner_strategy: Optional[SamplerStrategy[Array]] = None,
    nouter_approx: int = 100000,
    ninner_approx: int = 1000,
    outer_seed: Optional[int] = None,
    inner_seed: Optional[int] = None,
) -> KLOEDObjective[Array]:
    """Create a KLOEDObjective with specified quadrature.

    This factory function handles the joint sampling required for correct
    OED computation. The outer loop requires joint samples from both the
    prior (nparams dimensions) and observation noise (nobs dimensions).
    The latent noise samples are always standard normal N(0,1) for the
    reparameterization trick.

    The forward model can be any function satisfying FunctionProtocol,
    enabling both linear and nonlinear models.

    Parameters
    ----------
    prior : IndependentJoint[Array]
        Prior distribution over parameters.
    forward_model : FunctionProtocol[Array]
        Forward model mapping parameters to observations.
        Must satisfy: nvars() == prior.nvars()
        The number of observations is determined by nqoi().
        Input shape: (nparams, nsamples), Output shape: (nobs, nsamples)
    noise_variances : Array
        Observation noise variances. Shape: (nobs,)
    bkd : Backend[Array]
        Computational backend.
    outer_strategy : SamplerStrategy[Array], optional
        Draws the outer-loop samples, e.g. ``GaussStrategy()``,
        ``MCStrategy()``, ``HaltonStrategy()`` or ``SobolStrategy()``.
        Default ``GaussStrategy()``.
    inner_strategy : SamplerStrategy[Array], optional
        Draws the inner-loop samples. Default ``GaussStrategy()``.
    nouter_approx : int, optional
        Approximate number of outer loop samples. For Gauss quadrature,
        actual count is npoints_1d^(nparams+nobs). Default 100000.
    ninner_approx : int, optional
        Approximate number of inner loop samples. For Gauss quadrature,
        actual count is npoints_1d^nparams. Default 1000.
    outer_seed : int, optional
        Random seed for outer loop sampling. Ignored for Gauss quadrature.
    inner_seed : int, optional
        Random seed for inner loop sampling. Ignored for Gauss quadrature.

    Returns
    -------
    KLOEDObjective[Array]
        The configured KL-OED objective.

    Raises
    ------
    ValueError
        If forward_model.nvars() doesn't match prior.nvars().
    TypeError
        If a strategy does not satisfy SamplerStrategy, or Gauss
        quadrature is requested but marginals are not Gaussian.
    """
    if outer_strategy is None:
        outer_strategy = GaussStrategy()
    if inner_strategy is None:
        inner_strategy = GaussStrategy()
    for name, strategy in (
        ("outer_strategy", outer_strategy),
        ("inner_strategy", inner_strategy),
    ):
        if not isinstance(strategy, SamplerStrategy):
            raise TypeError(
                f"{name} must satisfy SamplerStrategy, got {type(strategy).__name__}"
            )
    nobs = forward_model.nqoi()
    nparams = prior.nvars()

    # Validate dimensions
    if forward_model.nvars() != nparams:
        raise ValueError(
            f"forward_model.nvars() ({forward_model.nvars()}) must match "
            f"prior.nvars() ({nparams})"
        )

    # Build joint distribution for outer loop: [prior, latent]
    # Latent is always standard normal N(0,1) for reparameterization trick
    outer_marginals: List[MarginalProtocol[Array]] = list(prior.marginals())
    outer_marginals += [GaussianMarginal(0.0, 1.0, bkd) for _ in range(nobs)]
    outer_joint = IndependentJoint(outer_marginals, bkd)

    # Sample from outer joint distribution
    outer_samples, outer_weights = outer_strategy.sample(
        outer_joint, nouter_approx, bkd, outer_seed
    )

    # Sample from prior for inner loop
    inner_samples, inner_weights = inner_strategy.sample(
        prior, ninner_approx, bkd, inner_seed
    )

    # Split outer samples into prior parameters and latent noise
    theta_outer = outer_samples[:nparams, :]
    latent_samples = outer_samples[nparams:, :]

    # Compute forward model outputs (shapes) - works for ANY forward model
    outer_shapes = forward_model(theta_outer)  # (nobs, nouter)
    inner_shapes = forward_model(inner_samples)  # (nobs, ninner)

    # Create likelihood and objective
    inner_likelihood = GaussianOEDInnerLoopLikelihood(noise_variances, bkd)

    return KLOEDObjective(
        inner_likelihood,
        outer_shapes,
        latent_samples,
        inner_shapes,
        outer_weights,
        inner_weights,
        bkd,
    )


def create_kl_oed_objective_from_data(
    noise_variances: Array,
    outer_shapes: Array,
    inner_shapes: Array,
    latent_samples: Array,
    bkd: Backend[Array],
    outer_quad_weights: Optional[Array] = None,
    inner_quad_weights: Optional[Array] = None,
) -> KLOEDObjective[Array]:
    """Create a KL-OED objective from data arrays.

    Convenience factory function that creates the likelihood and objective
    in one step from pre-computed model outputs.

    Parameters
    ----------
    noise_variances : Array
        Base noise variances. Shape: (nobs,)
    outer_shapes : Array
        Model outputs for outer samples. Shape: (nobs, nouter)
    inner_shapes : Array
        Model outputs for inner samples. Shape: (nobs, ninner)
    latent_samples : Array
        Latent noise samples. Shape: (nobs, nouter)
    bkd : Backend[Array]
        Computational backend.
    outer_quad_weights : Array, optional
        Quadrature weights for outer expectation. Shape: (nouter,)
    inner_quad_weights : Array, optional
        Quadrature weights for evidence integration. Shape: (ninner,)

    Returns
    -------
    KLOEDObjective[Array]
        The configured objective function.
    """
    inner_likelihood = GaussianOEDInnerLoopLikelihood(noise_variances, bkd)
    return KLOEDObjective(
        inner_likelihood,
        outer_shapes,
        latent_samples,
        inner_shapes,
        outer_quad_weights,
        inner_quad_weights,
        bkd,
    )
