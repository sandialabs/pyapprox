"""Reference measures that cubature rules declare.

A reference rule's points and probability weights approximate integrals
against one of these measures; a transform states which of them it can
push forward. Each is a frozen value object and a type: a rule declaring
:class:`UniformUnitCube` cannot be paired with a transform that accepts
only measures on [-1, 1]^d without a mypy error.

The hierarchy groups measures by support, because an affine map onto a
box needs only the support, while an inverse-CDF map needs the uniform
measure itself.
"""

from dataclasses import dataclass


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
class SymmetricCubeMeasure(ReferenceMeasure):
    """A probability measure supported on [-1, 1]^d."""


@dataclass(frozen=True)
class UniformSymmetricCube(SymmetricCubeMeasure):
    """The uniform probability measure on [-1, 1]^d."""


@dataclass(frozen=True)
class UnitCubeMeasure(ReferenceMeasure):
    """A probability measure supported on [0, 1]^d."""


@dataclass(frozen=True)
class UniformUnitCube(UnitCubeMeasure):
    """The uniform probability measure on [0, 1]^d."""
