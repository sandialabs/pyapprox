"""Map points on the unit cube to a joint distribution by its inverse CDF.

For independent marginals, the componentwise inverse CDF pushes the
uniform measure on [0, 1]^d forward to the joint distribution, so a
quasi-Monte Carlo sequence or Latin hypercube design on the unit cube,
mapped by :class:`InverseCDFTransform`, samples the joint with its
weights unchanged.
"""

from typing import Generic, Protocol, runtime_checkable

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

    Points uniform on the unit cube map to the joint of independent
    marginals; points from another measure map to some other
    distribution, which is the caller's choice. No probabilities are
    clipped: a reference point at exactly 0 or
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

    def map_from_canonical(self, samples: Array) -> Array:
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
