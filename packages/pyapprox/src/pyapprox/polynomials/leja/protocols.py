"""Protocols for Leja sequence generation.

This module defines protocols for:
- The univariate and multivariate bases Leja sequences are built from
- Weighting strategies for Leja optimization
- The optimizers that univariate Leja sequences place points with
- Univariate Leja sequence generation
- Multivariate Leja sampling
"""

from typing import Generic, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class LejaOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of one bounded Leja point search."""

    def fun(self) -> float:
        """Return the objective value at the optimum."""
        ...

    def optima(self) -> Array_co:
        """Return the optimal point. Shape: (nvars, 1)"""
        ...


@runtime_checkable
class LejaOptimizerProtocol(Protocol, Generic[Array]):
    """The run a univariate Leja sequence makes for each initial guess.

    The formulation holds the Leja objective and that guess's bounds, of
    shape (nvars, 2); the run holds no per-search state, so one serves
    every search.
    """

    def minimize(
        self, formulation: Formulation[Array, Array], start: Iterate[Array]
    ) -> LejaOptimizationResultProtocol[Array]:
        """Minimize from ``start``, a point of shape (nvars, 1)."""
        ...


@runtime_checkable
class LejaBasisProtocol(Protocol, Generic[Array]):
    """A multivariate basis, as the Leja and Fekete samplers use it.

    The samplers factorize the basis matrix at the candidate samples,
    so evaluation is all they need.
    """

    def __call__(self, samples: Array) -> Array:
        """Evaluate the basis functions at sample points.

        Parameters
        ----------
        samples : Array
            Sample points. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Basis values. Shape: (nsamples, nterms)
        """
        ...


@runtime_checkable
class LejaBasis1DProtocol(Protocol, Generic[Array]):
    """A univariate basis, as the univariate Leja objectives use it.

    The objectives grow the basis one or two terms at a time, evaluate
    it, and evaluate its first derivative for their analytic jacobians.
    """

    def set_nterms(self, nterms: int) -> None:
        """Set the number of basis terms."""
        ...

    def nterms(self) -> int:
        """Return the number of basis terms."""
        ...

    def __call__(self, samples: Array) -> Array:
        """Evaluate the basis functions at sample points.

        Parameters
        ----------
        samples : Array
            Sample points. Shape: (1, nsamples)

        Returns
        -------
        Array
            Basis values. Shape: (nsamples, nterms)
        """
        ...

    def derivatives(self, samples: Array, order: int) -> Array:
        """Evaluate derivatives of the basis functions of a given order.

        Parameters
        ----------
        samples : Array
            Sample points. Shape: (1, nsamples)
        order : int
            Derivative order. 0 = values, 1 = first derivative, etc.

        Returns
        -------
        Array
            Derivatives. Shape: (nsamples, nterms)
        """
        ...


@runtime_checkable
class LejaWeightingProtocol(Protocol, Generic[Array]):
    """Protocol for Leja weighting strategies.

    Weighting strategies determine how candidate points are weighted
    during Leja sequence optimization.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def __call__(self, samples: Array, basis_values: Array) -> Array:
        """Compute weights for samples.

        Parameters
        ----------
        samples : Array
            Sample locations. Shape: (1, nsamples) for univariate
        basis_values : Array
            Basis function values at samples. Shape: (nsamples, nterms)

        Returns
        -------
        Array
            Weights for each sample. Shape: (nsamples, 1)
        """
        ...

    def jacobian(
        self, samples: Array, basis_values: Array, basis_jacobians: Array
    ) -> Array:
        """Compute Jacobian of weights with respect to samples.

        Required: the Leja objectives' analytic jacobians depend on the
        weight derivative, and a silent zero here would corrupt them.

        Parameters
        ----------
        samples : Array
            Sample locations. Shape: (1, nsamples)
        basis_values : Array
            Basis function values at samples. Shape: (nsamples, nterms)
        basis_jacobians : Array
            Jacobians of basis functions. Shape: (nsamples, nterms)

        Returns
        -------
        Array
            Weight Jacobians. Shape: (nsamples, 1)
        """
        ...


@runtime_checkable
class LejaSequence1DProtocol(Protocol, Generic[Array]):
    """Protocol for univariate Leja sequences.

    Univariate Leja sequences generate nested sequences of points
    on a 1D domain that are optimal for polynomial interpolation.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Get Leja sequence with specified number of points.

        Parameters
        ----------
        npoints : int
            Number of points in sequence.

        Returns
        -------
        Tuple[Array, Array]
            (samples, weights) with shapes (1, npoints) and (npoints, 1)
        """
        ...

    def extend(self, n_new_points: int) -> None:
        """Extend sequence by adding new points.

        Parameters
        ----------
        n_new_points : int
            Number of new points to add.
        """
        ...

    def npoints(self) -> int:
        """Return current number of points in sequence."""
        ...

    def clear_cache(self) -> None:
        """Clear cached sequence data."""
        ...


@runtime_checkable
class LejaFactorizerProtocol(Protocol, Generic[Array]):
    """The incremental pivoted LU a multivariate Leja sampler drives.

    Pivots are rows (candidates) of the weighted (ncandidates, nterms)
    matrix. ``rescale_rows`` switches to ``diag(scale) @ matrix`` keeping
    the pivots (new weights); ``add_columns`` appends basis functions.
    """

    def update(self, npivots: int) -> Tuple[Array, Array]:
        """Continue the factorization to ``npivots`` pivots."""
        ...

    def npivots(self) -> int:
        """Return number of completed pivots."""
        ...

    def pivots(self) -> Array:
        """Return the pivot (row) indices so far."""
        ...

    def success(self) -> bool:
        """Return True if the last factorization completed."""
        ...

    def termination_message(self) -> str:
        """Return the termination status message."""
        ...

    def add_columns(self, new_cols: Array) -> None:
        """Append columns. Shape: (ncandidates, nnew)."""
        ...

    def rescale_rows(self, scale: Array) -> None:
        """Rescale the rows, keeping the pivots. Shape: (ncandidates,)."""
        ...


@runtime_checkable
class LejaFactorizerFactoryProtocol(Protocol, Generic[Array]):
    """Builds the sampler's factorizer; factorizer classes satisfy it."""

    def __call__(
        self,
        bkd: Backend[Array],
        matrix: Array,
        atol: float = ...,
        rtol: float = ...,
        init_pivots: Optional[Array] = ...,
    ) -> LejaFactorizerProtocol[Array]:
        """Return a factorizer of ``matrix`` (ncandidates, nterms).

        A pivot stops the selection when its magnitude is below ``atol +
        rtol`` times the largest pivot so far.
        """
        ...


@runtime_checkable
class LejaSamplerProtocol(Protocol, Generic[Array]):
    """Protocol for multivariate Leja-based samplers.

    Multivariate Leja samplers select points from a candidate set
    using pivoted factorization techniques.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def sample(self, nsamples: int) -> Array:
        """Generate Leja samples.

        Parameters
        ----------
        nsamples : int
            Number of samples to generate.

        Returns
        -------
        Array
            Selected samples. Shape: (nvars, nsamples)
        """
        ...

    def sample_incremental(self, n_new_samples: int) -> Array:
        """Add new samples incrementally.

        Parameters
        ----------
        n_new_samples : int
            Number of new samples to add.

        Returns
        -------
        Array
            The new samples only. Shape: (nvars, n_new_samples)
        """
        ...

    def nsamples(self) -> int:
        """Return current number of samples."""
        ...

    def get_selected_indices(self) -> Array:
        """Return indices of selected samples from candidate set."""
        ...


@runtime_checkable
class FeketeSamplerProtocol(Protocol, Generic[Array]):
    """Protocol for Fekete point samplers.

    Fekete samplers select all points at once (not incrementally)
    using pivoted QR factorization.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def sample(self, nsamples: int) -> Array:
        """Select Fekete points.

        Parameters
        ----------
        nsamples : int
            Number of points to select.

        Returns
        -------
        Array
            Selected samples. Shape: (nvars, nsamples)
        """
        ...

    def get_selected_indices(self) -> Array:
        """Return indices of selected samples from candidate set."""
        ...
