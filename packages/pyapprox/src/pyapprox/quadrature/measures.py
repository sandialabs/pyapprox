"""Reference measures that cubature rules declare.

A reference rule's points and probability weights approximate integrals
against one of these measures; a transform states which of them it can
push forward. Each is a frozen value object and a type: a rule declaring
:class:`UniformUnitCube` cannot be paired with a transform that accepts
only measures on [-1, 1]^d without a mypy error.

The hierarchy groups measures by support, because an affine map onto a
box needs only the support, while an inverse-CDF map needs the uniform
measure itself. Measures with a Lebesgue density derive from
:class:`ContinuousReferenceMeasure`, which a change of measure requires.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

from pyapprox.util.backends.protocols import Array, Backend


@dataclass(frozen=True)
class ReferenceMeasure:
    """A probability measure on a reference domain.

    Parameters
    ----------
    nvars : int
        Number of variables.

    Raises
    ------
    ValueError
        If ``nvars`` is not positive.
    """

    nvars: int

    def __post_init__(self) -> None:
        if self.nvars < 1:
            raise ValueError(f"nvars must be positive, got {self.nvars}")


@dataclass(frozen=True)
class ContinuousReferenceMeasure(ReferenceMeasure, ABC):
    """A reference measure with a density with respect to Lebesgue measure.

    A change of measure divides by this density, so only measures that
    have one can be reweighted to another target.
    """

    @abstractmethod
    def log_density(self, samples: Array, bkd: Backend[Array]) -> Array:
        """Return the log density at reference points (nvars, n); shape (1, n)."""
        ...


@dataclass(frozen=True)
class SymmetricCubeMeasure(ContinuousReferenceMeasure):
    """A probability measure with a density, supported on [-1, 1]^d."""


@dataclass(frozen=True)
class UniformSymmetricCube(SymmetricCubeMeasure):
    """The uniform probability measure on [-1, 1]^d, density 2^-d."""

    def log_density(self, samples: Array, bkd: Backend[Array]) -> Array:
        """Return -nvars log 2 at each point; shape (1, n)."""
        return bkd.full((1, samples.shape[1]), -self.nvars * math.log(2.0))


@dataclass(frozen=True)
class UnitCubeMeasure(ContinuousReferenceMeasure):
    """A probability measure with a density, supported on [0, 1]^d."""


@dataclass(frozen=True)
class UniformUnitCube(UnitCubeMeasure):
    """The uniform probability measure on [0, 1]^d, density 1."""

    def log_density(self, samples: Array, bkd: Backend[Array]) -> Array:
        """Return 0 at each point; shape (1, n)."""
        return bkd.zeros((1, samples.shape[1]))


@dataclass(frozen=True)
class ProductReference(ReferenceMeasure):
    """The product of reference measures of possibly different kinds.

    Factor i covers the next ``factors[i].nvars`` variables, in order.
    Its kind is not part of the type, so a transform accepting a
    ``ProductReference`` checks the factors in ``check_reference``.

    Parameters
    ----------
    nvars : int
        Number of variables; the sum of the factors'.
    factors : Tuple[ReferenceMeasure, ...]
        The factor measures, in variable order.

    Raises
    ------
    ValueError
        If there are no factors or ``nvars`` is not the factors' total.
    """

    factors: Tuple[ReferenceMeasure, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.factors) == 0:
            raise ValueError("factors must not be empty")
        total = sum(factor.nvars for factor in self.factors)
        if self.nvars != total:
            raise ValueError(f"nvars is {self.nvars} but the factors have {total}")
