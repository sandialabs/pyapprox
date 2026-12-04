"""
Halton quasi-Monte Carlo sampler.

This module provides a Halton sequence sampler on [0, 1]^d using
scipy.stats.qmc. To sample a distribution, map its points with
:class:`~pyapprox.quadrature.pushforward.CubatureSequence` and a
transform such as
:class:`~pyapprox.probability.transforms.inverse_cdf.InverseCDFTransform`.
"""

from typing import Generic, Optional, Tuple

from pyapprox.quadrature.measures import UniformUnitCube
from pyapprox.util.backends.protocols import Array, Backend


# TODO: newer versions of SciPy (v1.15+), the rvs method is
# being transitioned toward a more general sample method. We
# should add sample method to pyapprox.probability classes to
# supersede rvs allowing consistency with scipy and samplers
# used here.
class HaltonSampler(Generic[Array]):
    """
    Halton quasi-Monte Carlo sampler.

    Generates low-discrepancy samples on [0, 1]^d using the Halton sequence
    via scipy, with equal weights. Provides better coverage than random
    sampling for numerical integration.

    Implements ReferenceSequenceProtocol on the uniform measure of the
    unit cube, and QuadratureSamplerProtocol.

    Parameters
    ----------
    nvars : int
        Number of random variables.
    bkd : Backend[Array]
        Computational backend.
    start_index : int, optional
        Starting index in the Halton sequence. Default is 0.
        If > 0, the first `start_index` samples are skipped. Unscrambled,
        point 0 is the origin, which an unbounded inverse CDF maps to
        -inf.
    scramble : bool, optional
        If True, use Owen scrambling for improved uniformity. Default is True.
    seed : int, optional
        Random seed for scrambling reproducibility. Default is None.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> # Uniform samples in [0, 1]^3
    >>> sampler = HaltonSampler(3, bkd, scramble=False)
    >>> samples, weights = sampler.sample(100)
    >>> # Map to a distribution through its inverse CDF
    >>> from pyapprox.probability.joint import IndependentJoint
    >>> from pyapprox.probability.transforms import InverseCDFTransform
    >>> from pyapprox.probability.univariate import UniformMarginal
    >>> from pyapprox.quadrature.pushforward import CubatureSequence
    >>> marginals = [UniformMarginal(-1, 1, bkd) for _ in range(3)]
    >>> dist = IndependentJoint(marginals, bkd)
    >>> sequence = CubatureSequence(
    ...     HaltonSampler(3, bkd), InverseCDFTransform(dist)
    ... )
    >>> samples, weights = sequence.sample(100)  # samples in [-1, 1]^3
    """

    def __init__(
        self,
        nvars: int,
        bkd: Backend[Array],
        start_index: int = 0,
        scramble: bool = True,
        seed: Optional[int] = None,
    ):
        self._bkd = bkd
        self._nvars = nvars
        self._start_index = start_index
        self._scramble = scramble
        self._seed = seed
        self._reset_engine()

    def _reset_engine(self) -> None:
        """Create or reset the Halton engine."""
        from scipy.stats import qmc

        self._engine = qmc.Halton(
            d=self._nvars, scramble=self._scramble, seed=self._seed
        )
        # Skip to start_index if needed
        if self._start_index > 0:
            self._engine.fast_forward(self._start_index)
        self._current_index = self._start_index

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def nvars(self) -> int:
        """
        Return the number of random variables.

        Returns
        -------
        int
            Number of variables.
        """
        return self._nvars

    def reference_measure(self) -> UniformUnitCube:
        """Return the uniform measure on [0, 1]^nvars that the points approximate."""
        return UniformUnitCube(self._nvars)

    def reset(self) -> None:
        """Reset to starting index."""
        self._reset_engine()

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        """
        Generate Halton sequence samples with uniform weights.

        Parameters
        ----------
        nsamples : int
            Number of samples to generate.

        Returns
        -------
        samples : Array
            Quadrature points on [0, 1]^nvars. Shape: (nvars, nsamples)
        weights : Array
            Uniform quadrature weights. Shape: (nsamples,)
            Each weight is 1/nsamples.
        """
        # Generate samples: scipy returns (nsamples, nvars)
        samples_np = self._engine.random(n=nsamples)
        self._current_index += nsamples
        # Transpose to (nvars, nsamples) to match convention
        samples = self._bkd.asarray(samples_np.T)
        weights = self._bkd.ones((nsamples,)) / nsamples

        return samples, weights
