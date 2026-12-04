"""Map points on the unit cube to a joint distribution by its inverse CDF.

For independent marginals, the componentwise inverse CDF pushes the
uniform measure on [0, 1]^d forward to the joint distribution, so a
quasi-Monte Carlo sequence or Latin hypercube design on the unit cube,
mapped by :class:`InverseCDFTransform`, samples the joint with its
weights unchanged.
"""

from typing import Generic, Protocol, runtime_checkable

from pyapprox.quadrature.measures import UniformUnitCube
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class JointInvCDFProtocol(Protocol, Generic[Array]):
    """A joint distribution with a componentwise inverse CDF."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the number of variables."""
        ...

    def invcdf(self, probs: Array) -> Array:
        """Map probabilities (nvars, n) to quantiles (nvars, n)."""
        ...


class InverseCDFTransform(Generic[Array]):
    """Maps points on [0, 1]^d to a joint distribution by its inverse CDF.

    Accepts only the uniform measure on the unit cube, the measure whose
    pushforward under the inverse CDF of independent marginals is their
    joint. No probabilities are clipped: a reference point at exactly 0 or
    1 maps to the end of the marginal's support, which is infinite for an
    unbounded marginal. Scrambled sequences, or a start index of at least
    one, avoid those points.

    Parameters
    ----------
    joint : JointInvCDFProtocol[Array]
        The target distribution; its inverse CDF is applied to each
        variable.

    Raises
    ------
    TypeError
        If ``joint`` does not satisfy :class:`JointInvCDFProtocol`.
    """

    def __init__(self, joint: JointInvCDFProtocol[Array]) -> None:
        if not isinstance(joint, JointInvCDFProtocol):
            raise TypeError(
                f"joint must satisfy JointInvCDFProtocol, got {type(joint).__name__}"
            )
        self._joint = joint

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._joint.bkd()

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._joint.nvars()

    def check_reference(self, reference: UniformUnitCube) -> None:
        """Raise unless ``reference`` is the uniform measure on [0, 1]^nvars.

        Raises
        ------
        TypeError
            If ``reference`` is not a :class:`UniformUnitCube`.
        ValueError
            If its number of variables differs from the joint's.
        """
        if not isinstance(reference, UniformUnitCube):
            raise TypeError(
                "InverseCDFTransform maps a UniformUnitCube, "
                f"got {type(reference).__name__}"
            )
        if reference.nvars != self.nvars():
            raise ValueError(
                f"reference has {reference.nvars} variables, joint has {self.nvars()}"
            )

    def map_from_reference(self, samples: Array) -> Array:
        """Map points (nvars, n) on [0, 1]^nvars to the joint's quantiles.

        Raises
        ------
        ValueError
            If ``samples`` is not (nvars, n).
        """
        nvars = self.nvars()
        if samples.ndim != 2 or samples.shape[0] != nvars:
            raise ValueError(
                f"samples must have shape ({nvars}, n), got {tuple(samples.shape)}"
            )
        return self._joint.invcdf(samples)

    def __repr__(self) -> str:
        return f"InverseCDFTransform(joint={type(self._joint).__name__})"
