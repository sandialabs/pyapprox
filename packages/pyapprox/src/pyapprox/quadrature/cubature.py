"""Stroud cubature rules for hypercubes.

This module provides Stroud's cubature rules for the uniform probability
measure on [-1, 1]^d: the weights sum to 1, so a rule returns the mean of
the integrand over the cube. To integrate over another box, map the
points with a transform (``Cubature`` with ``BoxTransform`` in
:mod:`pyapprox.quadrature.pushforward`); the result is then the mean over
that box. The Lebesgue integral is the mean times the volume of the box
the points lie in: 2^d for [-1, 1]^d, prod(b_i - a_i) for a mapped box.
These rules are exact for polynomials up to a specified degree.

Available rules:
- CdD2: Degree 2 rule (2*d points)
- CdD3: Degree 3 rule (2^d points)
- CdD5: Degree 5 rule (2*d^2 + 1 points)

Reference:
    Stroud, A.H. "Approximate Calculation of Multiple Integrals",
    Prentice-Hall, 1971.
"""

import math
from typing import Callable, Generic, List, Tuple

from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend


class StroudCdD2(Generic[Array]):
    """Stroud's degree 2 cubature rule for hypercubes.

    Uses 2*d points, exact for polynomials up to degree 2.
    Points are at (+/- r, 0, ..., 0), (0, +/- r, 0, ...), etc.
    where r = sqrt(d/3).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    nvars : int
        Number of variables.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> rule = StroudCdD2(bkd, nvars=3)
    >>> samples, weights = rule()
    >>> print(f"nsamples = {samples.shape[1]}")
    nsamples = 6
    """

    def __init__(self, bkd: Backend[Array], nvars: int):
        self._bkd = bkd
        self._nvars = nvars
        self._samples, self._weights = self._build_rule()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def nsamples(self) -> int:
        """Return the number of samples."""
        return 2 * self._nvars

    def _build_rule(self) -> Tuple[Array, Array]:
        """Build cubature points and weights."""
        d = self._nvars
        nsamples = 2 * d

        # r = sqrt(d/3) for [-1,1]^d
        r = math.sqrt(d / 3.0)

        # Build samples: +/- r along each axis, as columns
        columns: List[List[float]] = []
        for dim in range(d):
            for sign in (1.0, -1.0):
                point = [0.0] * d
                point[dim] = sign * r
                columns.append(point)
        samples = self._bkd.transpose(self._bkd.asarray(columns))

        # Equal probability weights
        weights = self._bkd.full((nsamples,), 1.0 / nsamples)

        return samples, weights

    def reference_measure(self) -> UniformSymmetricCube:
        """Return the uniform probability measure on [-1, 1]^nvars."""
        return UniformSymmetricCube(self._nvars)

    def __call__(self) -> Tuple[Array, Array]:
        """Return cubature samples and weights summing to 1."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Mean of func over [-1, 1]^d; func returns (nqoi, nsamples).

        Returns shape (nqoi, 1).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return f"StroudCdD2(nvars={self._nvars}, nsamples={self.nsamples()})"


class StroudCdD3(Generic[Array]):
    """Stroud's degree 3 cubature rule for hypercubes.

    Uses 2^d points at the vertices of a scaled hypercube.
    Exact for polynomials up to degree 3.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    nvars : int
        Number of variables.
    """

    def __init__(self, bkd: Backend[Array], nvars: int):
        self._bkd = bkd
        self._nvars = nvars
        self._samples, self._weights = self._build_rule()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def nsamples(self) -> int:
        """Return the number of samples."""
        return int(2**self._nvars)

    def _build_rule(self) -> Tuple[Array, Array]:
        """Build cubature points and weights."""
        d = self._nvars
        nsamples = 2**d

        # r = 1/sqrt(3) for [-1,1]^d
        r = 1.0 / math.sqrt(3.0)

        # Build samples at vertices of scaled hypercube, as columns
        columns: List[List[float]] = []
        for idx in range(nsamples):
            # Use bit representation to determine +/- r
            columns.append([r if (idx >> dim) & 1 else -r for dim in range(d)])
        samples = self._bkd.transpose(self._bkd.asarray(columns))

        # Equal probability weights
        weights = self._bkd.full((nsamples,), 1.0 / nsamples)

        return samples, weights

    def reference_measure(self) -> UniformSymmetricCube:
        """Return the uniform probability measure on [-1, 1]^nvars."""
        return UniformSymmetricCube(self._nvars)

    def __call__(self) -> Tuple[Array, Array]:
        """Return cubature samples and weights summing to 1."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Mean of func over [-1, 1]^d; func returns (nqoi, nsamples).

        Returns shape (nqoi, 1).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return f"StroudCdD3(nvars={self._nvars}, nsamples={self.nsamples()})"


class StroudCdD5(Generic[Array]):
    """Stroud's degree 5 cubature rule for hypercubes.

    Uses 2*d^2 + 1 points, exact for polynomials up to degree 5.
    Includes the origin plus points along coordinate axes and
    coordinate planes.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    nvars : int
        Number of variables.
    """

    def __init__(self, bkd: Backend[Array], nvars: int):
        self._bkd = bkd
        self._nvars = nvars
        self._samples, self._weights = self._build_rule()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def nsamples(self) -> int:
        """Return the number of samples."""
        return 2 * self._nvars**2 + 1

    def _build_rule(self) -> Tuple[Array, Array]:
        """Build cubature points and weights.

        Uses the Hammer-Stroud formula with probability weights (sum to 1).
        """
        d = self._nvars
        nsamples = 2 * d * d + 1

        # Parameters for degree 5 rule (Hammer-Stroud)
        r = math.sqrt(3.0 / 5.0)

        # Weights (uniform, sum to 1)
        w0 = (25.0 * d * d - 115.0 * d + 162.0) / 162.0
        w1 = (70.0 - 25.0 * d) / 162.0
        w2 = 25.0 / 324.0

        # Points as columns, collected with their weights
        columns: List[List[float]] = []
        point_weights: List[float] = []

        # Center point
        columns.append([0.0] * d)
        point_weights.append(w0)

        # Points along axes: (+/- r, 0, ..., 0), etc.
        for dim in range(d):
            for value in (r, -r):
                point = [0.0] * d
                point[dim] = value
                columns.append(point)
                point_weights.append(w1)

        # Points along diagonals: (+/- r, +/- r, 0, ..., 0), etc.
        for i in range(d):
            for j in range(i + 1, d):
                for ri in [-r, r]:
                    for rj in [-r, r]:
                        point = [0.0] * d
                        point[i] = ri
                        point[j] = rj
                        columns.append(point)
                        point_weights.append(w2)

        if len(columns) != nsamples:
            raise RuntimeError(f"built {len(columns)} points, expected {nsamples}")
        samples = self._bkd.transpose(self._bkd.asarray(columns))

        weights = self._bkd.asarray(point_weights)

        return samples, weights

    def reference_measure(self) -> UniformSymmetricCube:
        """Return the uniform probability measure on [-1, 1]^nvars."""
        return UniformSymmetricCube(self._nvars)

    def __call__(self) -> Tuple[Array, Array]:
        """Return cubature samples and weights summing to 1."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Mean of func over [-1, 1]^d; func returns (nqoi, nsamples).

        Returns shape (nqoi, 1).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return f"StroudCdD5(nvars={self._nvars}, nsamples={self.nsamples()})"
