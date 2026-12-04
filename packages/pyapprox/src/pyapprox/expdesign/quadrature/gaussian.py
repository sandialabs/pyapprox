"""
Gaussian quadrature sampler for OED.

This module provides a sampler with the tensor product Gauss-Hermite rule
for independent standard normal variables, built by
:func:`~pyapprox.surrogates.affine.marginal_quadrature.cubature_for_marginals`.
"""

from typing import Generic, Tuple

from pyapprox.probability.univariate.gaussian import GaussianMarginal
from pyapprox.surrogates.affine.marginal_quadrature import cubature_for_marginals
from pyapprox.util.backends.protocols import Array, Backend


# TODO: should work for any marginals, not just standard normal.
class GaussianQuadratureSampler(Generic[Array]):
    """
    Tensor product Gaussian quadrature sampler for standard normal.

    Wraps the surrogates quadrature infrastructure to provide Gauss-Hermite
    quadrature with a sampler interface suitable for OED.

    Implements QuadratureSamplerProtocol.

    Parameters
    ----------
    nvars : int
        Number of random variables.
    bkd : Backend[Array]
        Computational backend.
    npoints_1d : int, optional
        Number of quadrature points per dimension. Default is 5.

    Notes
    -----
    The total number of quadrature points is `npoints_1d ** nvars`, which
    grows exponentially with dimension. This sampler is most appropriate
    for low-dimensional problems (nvars <= 5).

    The quadrature exactly integrates polynomials of degree up to
    `2 * npoints_1d - 1` against the standard normal density.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> sampler = GaussianQuadratureSampler(2, bkd, npoints_1d=5)
    >>> samples, weights = sampler.sample(0)  # nsamples is ignored
    >>> samples.shape  # (2, 25)
    >>> weights.shape  # (25,)
    """

    def __init__(
        self,
        nvars: int,
        bkd: Backend[Array],
        npoints_1d: int = 5,
    ):
        self._bkd = bkd
        self._nvars = nvars
        self._npoints_1d = npoints_1d
        self._samples, self._weights = self._build_quadrature()

    def _build_quadrature(self) -> Tuple[Array, Array]:
        """Build the tensor product Gauss-Hermite samples and weights."""
        marginals = [GaussianMarginal(0.0, 1.0, self._bkd) for _ in range(self._nvars)]
        cubature = cubature_for_marginals(
            marginals, [self._npoints_1d] * self._nvars, self._bkd
        )
        return cubature()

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

    def reset(self) -> None:
        """Reset does nothing for deterministic quadrature."""
        pass

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        """
        Return Gaussian quadrature samples.

        Note: nsamples is ignored; returns all quadrature points.

        Parameters
        ----------
        nsamples : int
            Ignored. Returns all npoints_1d^nvars points.

        Returns
        -------
        samples : Array
            Quadrature points. Shape: (nvars, npoints_total)
        weights : Array
            Quadrature weights. Shape: (npoints_total,)
        """
        return self._samples, self._weights

    def npoints(self) -> int:
        """
        Return the total number of quadrature points.

        Returns
        -------
        int
            Total number of points (npoints_1d ** nvars).
        """
        return self._samples.shape[1]
