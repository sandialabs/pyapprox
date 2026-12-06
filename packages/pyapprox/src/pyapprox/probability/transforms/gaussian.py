"""
Gaussian probability transforms.

Provides transforms to/from standard normal space using the
probability integral transform (CDF/inverse CDF).
"""

import math
from typing import Generic, List, Protocol, Sequence, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Backend

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


@runtime_checkable
class GaussianTransformMarginalProtocol(Protocol, Generic[Array]):
    """What a Gaussian transform needs from a univariate marginal.

    ``sf`` is ``1 - cdf`` computed directly and ``isf`` its inverse, so
    the transform keeps its accuracy in the upper tail, where ``cdf``
    rounds to 1.
    """

    def nvars(self) -> int: ...

    def cdf(self, samples: Array) -> Array: ...

    def sf(self, samples: Array) -> Array: ...

    def invcdf(self, probs: Array) -> Array: ...

    def isf(self, survival: Array) -> Array: ...

    def logpdf(self, samples: Array) -> Array: ...


# TODO: Name should reflect it applies to a Univariate Gaussian
class GaussianTransform(Generic[Array]):
    """
    Transform a single marginal to/from standard normal.

    Uses the probability integral transform:
        y = Phi^{-1}(F(x))  (to canonical/standard normal)
        x = F^{-1}(Phi(y))  (from canonical)

    where F is the CDF of the marginal, Phi is standard normal CDF.

    Phi, its inverse and the normal density are backend operations, so
    both maps carry the marginal's derivatives through automatic
    differentiation. Nothing is clipped: F(x) = 0 maps to -inf and
    F(x) = 1 to +inf. Above the median both maps use the survival
    function, ``y = -Phi^{-1}(S(x))`` and ``x = S^{-1}(Phi(-y))``, so
    both tails are as accurate as the marginal's ``cdf``, ``sf``,
    ``invcdf`` and ``isf``.

    Parameters
    ----------
    marginal : GaussianTransformMarginalProtocol[Array]
        The marginal distribution.
    bkd : Backend[Array]
        Computational backend.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.stats import uniform
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate.scipy_continuous import (
    ...     ScipyContinuousMarginal,
    ... )
    >>> bkd = NumpyBkd()
    >>> marginal = ScipyContinuousMarginal(uniform(0, 1), bkd)
    >>> transform = GaussianTransform(marginal, bkd)
    >>> x = np.array([[0.5]])  # median of uniform, shape (1, 1)
    >>> y = transform.map_to_canonical(x)  # should be 0 (median of normal)
    """

    def __init__(
        self,
        marginal: GaussianTransformMarginalProtocol[Array],
        bkd: Backend[Array],
    ):
        if not isinstance(marginal, GaussianTransformMarginalProtocol):
            raise TypeError(
                "marginal must satisfy GaussianTransformMarginalProtocol "
                f"(cdf, sf, invcdf, isf, logpdf), got {type(marginal).__name__}"
            )
        if marginal.nvars() != 1:
            raise ValueError(
                f"GaussianTransform requires univariate marginal (nvars=1), "
                f"got nvars={marginal.nvars()}"
            )
        self._bkd = bkd
        self._marginal = marginal

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables (always 1)."""
        return 1

    def _log_normal_pdf(self, canonical_samples: Array) -> Array:
        """Log of the standard normal density."""
        return -0.5 * canonical_samples * canonical_samples - _HALF_LOG_2PI

    def marginal(self) -> GaussianTransformMarginalProtocol[Array]:
        """Return the marginal distribution."""
        return self._marginal

    def _validate_input(self, samples: Array) -> None:
        """Validate that input is 2D with shape (1, nsamples)."""
        if samples.ndim != 2:
            raise ValueError(
                f"Expected 2D array with shape (1, nsamples), got {samples.ndim}D"
            )
        if samples.shape[0] != 1:
            raise ValueError(f"Expected 1 variable, got {samples.shape[0]}")

    def map_to_canonical(self, samples: Array) -> Array:
        """
        Transform samples to standard normal space.

        y = Phi^{-1}(F(x)) where F(x) <= 1/2, -Phi^{-1}(S(x)) above.

        Parameters
        ----------
        samples : Array
            Samples from the marginal. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Samples in standard normal space. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with shape (1, nsamples)
        """
        self._validate_input(samples)
        bkd = self._bkd
        probs = self._marginal.cdf(samples)
        survival = self._marginal.sf(samples)
        lower = probs <= 0.5
        # Each branch sees 1/2 where unused, so the other tail's end
        # (ndtri(0) = -inf) sends no NaN into the gradient.
        from_lower = bkd.ndtri(bkd.where(lower, probs, 0.5))
        from_upper = -bkd.ndtri(bkd.where(lower, 0.5, survival))
        return bkd.reshape(bkd.where(lower, from_lower, from_upper), (1, -1))

    def map_from_canonical(self, canonical_samples: Array) -> Array:
        """
        Transform from standard normal space to marginal space.

        x = F^{-1}(Phi(y)) where y <= 0, S^{-1}(Phi(-y)) above.

        Parameters
        ----------
        canonical_samples : Array
            Standard normal samples. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Samples from the marginal. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with shape (1, nsamples)
        """
        self._validate_input(canonical_samples)
        bkd = self._bkd
        lower = canonical_samples <= 0.0
        # Each branch sees y = 0 where unused, so the other tail's end
        # (an infinite quantile) sends no NaN into the gradient.
        from_lower = self._marginal.invcdf(
            bkd.ndtr(bkd.where(lower, canonical_samples, 0.0))
        )
        from_upper = self._marginal.isf(
            bkd.ndtr(-bkd.where(lower, 0.0, canonical_samples))
        )
        return bkd.where(lower, from_lower, from_upper)

    def map_to_canonical_with_jacobian(self, samples: Array) -> Tuple[Array, Array]:
        """
        Transform to standard normal with Jacobian.

        The Jacobian is:
            dy/dx = f(x) / phi(y)

        where f is the marginal PDF, phi is standard normal PDF.

        Parameters
        ----------
        samples : Array
            Samples from the marginal. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Tuple[Array, Array]
            canonical : Standard normal samples. Shape: (1, nsamples)
            jacobian : dy/dx values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with shape (1, nsamples)
        """
        self._validate_input(samples)
        canonical = self.map_to_canonical(samples)

        # f(x) / phi(y), formed in logs so it stays finite in the tails
        jacobian = self._bkd.exp(
            self._marginal.logpdf(samples) - self._log_normal_pdf(canonical)
        )

        return canonical, jacobian

    def map_from_canonical_with_jacobian(
        self, canonical_samples: Array
    ) -> Tuple[Array, Array]:
        """
        Transform from standard normal with Jacobian.

        The Jacobian is:
            dx/dy = phi(y) / f(x)

        Parameters
        ----------
        canonical_samples : Array
            Standard normal samples. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Tuple[Array, Array]
            samples : Marginal samples. Shape: (1, nsamples)
            jacobian : dx/dy values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with shape (1, nsamples)
        """
        self._validate_input(canonical_samples)
        samples = self.map_from_canonical(canonical_samples)

        # phi(y) / f(x), formed in logs so it stays finite in the tails
        jacobian = self._bkd.exp(
            self._log_normal_pdf(canonical_samples) - self._marginal.logpdf(samples)
        )

        return samples, jacobian

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GaussianTransform(marginal={self._marginal})"


# TODO: Is there a reason that we need an indendent transform
# just for Gaussians can we just have a transform that takes in any
# marginal satisfying a protocol
class IndependentGaussianTransform(Generic[Array]):
    """
    Transform independent marginals to standard normal space.

    Applies GaussianTransform to each dimension independently:
        y_i = Phi^{-1}(F_i(x_i))

    Parameters
    ----------
    marginals : Sequence[GaussianTransformMarginalProtocol[Array]]
        The marginal distributions, one per variable.
    bkd : Backend[Array]
        Computational backend.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.stats import uniform, beta
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate.scipy_continuous import (
    ...     ScipyContinuousMarginal,
    ... )
    >>> bkd = NumpyBkd()
    >>> marginals = [
    ...     ScipyContinuousMarginal(uniform(0, 1), bkd),
    ...     ScipyContinuousMarginal(beta(2, 5), bkd),
    ... ]
    >>> transform = IndependentGaussianTransform(marginals, bkd)
    >>> x = np.array([[0.5], [0.3]])  # Shape: (2, 1)
    >>> y = transform.map_to_canonical(x)  # Standard normal samples
    """

    def __init__(
        self,
        marginals: Sequence[GaussianTransformMarginalProtocol[Array]],
        bkd: Backend[Array],
    ):
        self._bkd = bkd
        self._marginals = list(marginals)
        self._nvars = len(marginals)
        self._transforms = [GaussianTransform(m, bkd) for m in marginals]

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def marginals(self) -> List[GaussianTransformMarginalProtocol[Array]]:
        """Return list of marginal distributions."""
        return self._marginals

    def _validate_input(self, samples: Array) -> None:
        """Validate that input is 2D with shape (nvars, nsamples)."""
        if samples.ndim != 2:
            raise ValueError(
                f"Expected 2D array with shape (nvars, nsamples), got {samples.ndim}D"
            )
        if samples.shape[0] != self._nvars:
            raise ValueError(
                f"Expected {self._nvars} variables, got {samples.shape[0]}"
            )

    def map_to_canonical(self, samples: Array) -> Array:
        """
        Transform samples to standard normal space.

        Parameters
        ----------
        samples : Array
            Samples from the joint. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Array
            Standard normal samples. Shape: (nvars, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        self._validate_input(samples)

        canonical_list = []
        for i, transform in enumerate(self._transforms):
            # Reshape row to (1, nsamples) for univariate transform
            row_2d = self._bkd.reshape(samples[i], (1, -1))
            canon = transform.map_to_canonical(row_2d)
            canonical_list.append(canon[0])  # Back to 1D for stacking

        return self._bkd.stack(canonical_list, axis=0)

    def map_from_canonical(self, canonical_samples: Array) -> Array:
        """
        Transform from standard normal space.

        Parameters
        ----------
        canonical_samples : Array
            Standard normal samples. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Array
            Samples from the joint. Shape: (nvars, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        self._validate_input(canonical_samples)

        samples_list = []
        for i, transform in enumerate(self._transforms):
            # Reshape row to (1, nsamples) for univariate transform
            row_2d = self._bkd.reshape(canonical_samples[i], (1, -1))
            samp = transform.map_from_canonical(row_2d)
            samples_list.append(samp[0])  # Back to 1D for stacking

        return self._bkd.stack(samples_list, axis=0)

    def map_to_canonical_with_jacobian(self, samples: Array) -> Tuple[Array, Array]:
        """
        Transform to standard normal with Jacobian diagonal.

        For independent marginals, the Jacobian is diagonal:
            dy_i/dx_i = f_i(x_i) / phi(y_i)

        Parameters
        ----------
        samples : Array
            Samples from the joint. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Tuple[Array, Array]
            canonical : Standard normal samples. Shape: (nvars, nsamples)
            jacobian_diag : Diagonal Jacobian. Shape: (nvars, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        self._validate_input(samples)

        canonical_list = []
        jacobian_list = []
        for i, transform in enumerate(self._transforms):
            # Reshape row to (1, nsamples) for univariate transform
            row_2d = self._bkd.reshape(samples[i], (1, -1))
            canon, jac = transform.map_to_canonical_with_jacobian(row_2d)
            canonical_list.append(canon[0])  # Back to 1D for stacking
            jacobian_list.append(jac[0])

        return (
            self._bkd.stack(canonical_list, axis=0),
            self._bkd.stack(jacobian_list, axis=0),
        )

    def map_from_canonical_with_jacobian(
        self, canonical_samples: Array
    ) -> Tuple[Array, Array]:
        """
        Transform from standard normal with Jacobian diagonal.

        Parameters
        ----------
        canonical_samples : Array
            Standard normal samples. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Tuple[Array, Array]
            samples : Joint samples. Shape: (nvars, nsamples)
            jacobian_diag : Diagonal Jacobian. Shape: (nvars, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        self._validate_input(canonical_samples)

        samples_list = []
        jacobian_list = []
        for i, transform in enumerate(self._transforms):
            # Reshape row to (1, nsamples) for univariate transform
            row_2d = self._bkd.reshape(canonical_samples[i], (1, -1))
            samp, jac = transform.map_from_canonical_with_jacobian(row_2d)
            samples_list.append(samp[0])  # Back to 1D for stacking
            jacobian_list.append(jac[0])

        return (
            self._bkd.stack(samples_list, axis=0),
            self._bkd.stack(jacobian_list, axis=0),
        )

    def log_det_jacobian_to_canonical(self, samples: Array) -> Array:
        """
        Compute log absolute determinant of Jacobian (to canonical).

        For separable transforms:
            log|det(J)| = sum_i log|dy_i/dx_i|

        Parameters
        ----------
        samples : Array
            Samples from the joint. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Array
            Log determinant. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        _, jacobian_diag = self.map_to_canonical_with_jacobian(samples)
        result = self._bkd.sum(self._bkd.log(self._bkd.abs(jacobian_diag)), axis=0)
        return self._bkd.reshape(result, (1, -1))

    def log_det_jacobian_from_canonical(self, canonical_samples: Array) -> Array:
        """
        Compute log absolute determinant of Jacobian (from canonical).

        Parameters
        ----------
        canonical_samples : Array
            Standard normal samples. Shape: (nvars, nsamples) - must be 2D

        Returns
        -------
        Array
            Log determinant. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D with correct shape
        """
        _, jacobian_diag = self.map_from_canonical_with_jacobian(canonical_samples)
        result = self._bkd.sum(self._bkd.log(self._bkd.abs(jacobian_diag)), axis=0)
        return self._bkd.reshape(result, (1, -1))

    def __repr__(self) -> str:
        """Return string representation."""
        return f"IndependentGaussianTransform(nvars={self._nvars})"
