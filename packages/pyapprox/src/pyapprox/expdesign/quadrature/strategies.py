"""
Sampler strategies for OED quadrature.

A strategy draws samples and weights from a distribution for OED
expectation computation: Gauss-Hermite quadrature, Monte Carlo, or
quasi-Monte Carlo (Halton/Sobol). Callers pass a strategy object; a new
strategy satisfies :class:`SamplerStrategy` and needs no library change.
"""

from typing import Generic, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from pyapprox.probability.joint.independent import IndependentJoint
from pyapprox.probability.transforms.inverse_cdf import InverseCDFTransform
from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.quadrature.pushforward import CubatureSequence
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class SamplerStrategy(Protocol, Generic[Array]):
    """Protocol for sampler strategies.

    Sampler strategies generate samples and quadrature weights from a
    given distribution for use in OED expectation computation.
    """

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Generate samples and weights from the distribution.

        Parameters
        ----------
        distribution : IndependentJoint[Array]
            The joint distribution to sample from.
        n_approx : int
            Approximate number of samples. For Gauss quadrature, this is
            used to compute the 1D level. For MC/QMC, this is the exact
            number of samples.
        bkd : Backend[Array]
            Computational backend.
        seed : int, optional
            Random seed for reproducibility. Ignored for deterministic
            quadrature rules (e.g., Gauss).

        Returns
        -------
        samples : Array
            Sample points. Shape: (nvars, nsamples)
        weights : Array
            Quadrature weights. Shape: (nsamples,)
        """
        ...


class GaussStrategy(Generic[Array]):
    """Gauss-Hermite quadrature strategy for Gaussian marginals.

    Uses tensor product Gauss-Hermite quadrature for distributions with
    all Gaussian marginals. Samples are generated on standard normal and
    then transformed via affine transformation: x = mean + std * z.

    This is the most accurate strategy for Gaussian distributions, but
    only works when all marginals are GaussianMarginal.

    Raises
    ------
    TypeError
        If any marginal is not a GaussianMarginal.
    """

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Generate Gauss-Hermite quadrature samples.

        Parameters
        ----------
        distribution : IndependentJoint[Array]
            Joint distribution with all Gaussian marginals.
        n_approx : int
            Approximate total number of quadrature points. The actual
            number is npoints_1d^nvars where npoints_1d is computed as
            int(n_approx^(1/nvars)).
        bkd : Backend[Array]
            Computational backend.
        seed : int, optional
            Ignored (Gauss quadrature is deterministic).

        Returns
        -------
        samples : Array
            Quadrature points. Shape: (nvars, nsamples)
        weights : Array
            Quadrature weights. Shape: (nsamples,)

        Raises
        ------
        TypeError
            If any marginal is not a GaussianMarginal.
        """
        # Verify all marginals are Gaussian
        gaussians: List[GaussianMarginal[Array]] = []
        for i, m in enumerate(distribution.marginals()):
            if not isinstance(m, GaussianMarginal):
                raise TypeError(
                    f"Gauss quadrature requires GaussianMarginal, "
                    f"marginal {i} is {type(m).__name__}"
                )
            gaussians.append(m)

        nvars = distribution.nvars()
        npoints_1d = max(1, int(n_approx ** (1.0 / nvars)))

        # Import quadrature infrastructure
        from pyapprox.polynomials.univariate.globalpoly.hermite import (
            HermitePolynomial1D,
        )
        from pyapprox.polynomials.univariate.globalpoly.quadrature import (
            GaussQuadratureRule,
        )
        from pyapprox.quadrature.tensor_product import (
            TensorProductQuadratureRule,
        )

        # Create Hermite polynomial for standard normal
        hermite = HermitePolynomial1D(bkd, rho=0.0, prob_meas=True)
        gauss_rule = GaussQuadratureRule(hermite)

        # Wrapper to match TensorProductQuadratureRule interface
        # GaussQuadratureRule returns (points, weights) with shapes
        # (1, npoints) and (npoints, 1), but TensorProductQuadratureRule
        # expects 1D arrays
        def gauss_rule_1d(npts: int) -> Tuple[Array, Array]:
            pts, wts = gauss_rule(npts)
            return bkd.flatten(pts), bkd.flatten(wts)

        # Build tensor product rule
        tp_rule = TensorProductQuadratureRule(
            bkd,
            [gauss_rule_1d] * nvars,
            [npoints_1d] * nvars,
        )
        std_samples, weights = tp_rule()

        # Transform from standard normal to actual distribution
        # x_i = mean_i + std_i * z_i for each marginal
        means = bkd.asarray([[g.mean_value()] for g in gaussians])
        stds = bkd.asarray([[g.std()] for g in gaussians])
        return means + stds * std_samples, weights


class MCStrategy(Generic[Array]):
    """Monte Carlo sampling strategy.

    Uses the distribution's rvs() method to generate random samples
    with uniform weights (1/nsamples).
    """

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Generate Monte Carlo samples.

        Parameters
        ----------
        distribution : IndependentJoint[Array]
            Joint distribution to sample from.
        n_approx : int
            Number of samples to generate.
        bkd : Backend[Array]
            Computational backend.
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        samples : Array
            Random samples. Shape: (nvars, nsamples)
        weights : Array
            Uniform weights (1/nsamples). Shape: (nsamples,)
        """
        if seed is not None:
            np.random.seed(seed)
        samples = distribution.rvs(n_approx)
        weights = bkd.ones((n_approx,)) / n_approx
        return samples, weights


class HaltonStrategy(Generic[Array]):
    """Halton quasi-Monte Carlo sampling strategy.

    Uses Halton sequence with inverse CDF transformation for the
    distribution. Provides better coverage than random sampling.
    """

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Generate Halton sequence samples.

        Parameters
        ----------
        distribution : IndependentJoint[Array]
            Joint distribution to transform samples to.
        n_approx : int
            Number of samples to generate.
        bkd : Backend[Array]
            Computational backend.
        seed : int, optional
            Random seed for scrambling reproducibility.

        Returns
        -------
        samples : Array
            Halton sequence samples. Shape: (nvars, nsamples)
        weights : Array
            Uniform weights (1/nsamples). Shape: (nsamples,)
        """
        from pyapprox.quadrature.sampling.halton import HaltonSampler

        sequence = CubatureSequence(
            HaltonSampler(distribution.nvars(), bkd, seed=seed),
            InverseCDFTransform(distribution),
        )
        return sequence.sample(n_approx)


class SobolStrategy(Generic[Array]):
    """Sobol quasi-Monte Carlo sampling strategy.

    Uses Sobol sequence with inverse CDF transformation for the
    distribution. Provides better coverage than random sampling.
    """

    def sample(
        self,
        distribution: IndependentJoint[Array],
        n_approx: int,
        bkd: Backend[Array],
        seed: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Generate Sobol sequence samples.

        Parameters
        ----------
        distribution : IndependentJoint[Array]
            Joint distribution to transform samples to.
        n_approx : int
            Number of samples to generate.
        bkd : Backend[Array]
            Computational backend.
        seed : int, optional
            Random seed for scrambling reproducibility.

        Returns
        -------
        samples : Array
            Sobol sequence samples. Shape: (nvars, nsamples)
        weights : Array
            Uniform weights (1/nsamples). Shape: (nsamples,)
        """
        from pyapprox.quadrature.sampling.sobol import SobolSampler

        sequence = CubatureSequence(
            SobolSampler(distribution.nvars(), bkd, seed=seed),
            InverseCDFTransform(distribution),
        )
        return sequence.sample(n_approx)
