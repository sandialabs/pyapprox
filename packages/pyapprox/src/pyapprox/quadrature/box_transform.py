"""Affine map from [-1, 1]^d onto a box."""

from typing import Generic

from pyapprox.quadrature.measures import SymmetricCubeMeasure
from pyapprox.util.backends.protocols import Array, Backend


class BoxTransform(Generic[Array]):
    """Maps [-1, 1]^d onto the box ``domain`` coordinate by coordinate.

    Pushes forward any measure supported on [-1, 1]^d; the uniform one
    becomes the uniform probability measure on the box.

    Parameters
    ----------
    domain : Array
        Bounds [lb, ub] per variable. Shape: (nvars, 2)
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``domain`` is not (nvars, 2) or some lb is not below its ub.
    """

    def __init__(self, domain: Array, bkd: Backend[Array]) -> None:
        if domain.ndim != 2 or domain.shape[1] != 2:
            raise ValueError(
                f"domain must have shape (nvars, 2), got {tuple(domain.shape)}"
            )
        lower = domain[:, 0:1]
        upper = domain[:, 1:2]
        if not bkd.to_bool(bkd.all(lower < upper)):
            raise ValueError("each lower bound must be below its upper bound")
        self._bkd = bkd
        self._nvars = domain.shape[0]
        self._midpoint = (upper + lower) / 2.0
        self._half_width = (upper - lower) / 2.0

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def check_reference(self, reference: SymmetricCubeMeasure) -> None:
        """Raise unless ``reference`` is on [-1, 1]^nvars.

        Raises
        ------
        TypeError
            If ``reference`` is not a :class:`SymmetricCubeMeasure`.
        ValueError
            If its number of variables differs from the box's.
        """
        if not isinstance(reference, SymmetricCubeMeasure):
            raise TypeError(
                "BoxTransform maps measures on [-1, 1]^d, "
                f"got {type(reference).__name__}"
            )
        if reference.nvars != self._nvars:
            raise ValueError(
                f"reference has {reference.nvars} variables, box has {self._nvars}"
            )

    def map_from_reference(self, samples: Array) -> Array:
        """Map points (nvars, n) in [-1, 1]^d onto the box.

        Raises
        ------
        ValueError
            If ``samples`` is not (nvars, n).
        """
        if samples.ndim != 2 or samples.shape[0] != self._nvars:
            raise ValueError(
                f"samples must have shape ({self._nvars}, n), "
                f"got {tuple(samples.shape)}"
            )
        return self._midpoint + self._half_width * samples

    def log_abs_det_jacobian(self, samples: Array) -> Array:
        """Return log |det| of the map at reference points (nvars, n).

        The map is affine, so this is the constant sum of the log
        half-widths. Shape: (1, n)
        """
        log_det = self._bkd.sum(self._bkd.log(self._half_width))
        return log_det * self._bkd.ones((1, samples.shape[1]))

    def __repr__(self) -> str:
        return f"BoxTransform(nvars={self._nvars})"
