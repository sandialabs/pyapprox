"""Protocol for design criteria on a relaxed linear-Gaussian observation.

A criterion scores one target seen through the relaxed observation at
some design weights, and gives the gradient of that score with respect to
the weights ``w`` and the independent-noise variances ``nu``. It reads
whatever it needs from the observation: the posterior covariance for
A- and D-optimality, the two log-determinants for the expected
information gain. The relaxation and the chain rule through ``nu(w)`` are
applied by the design objective, not here.
"""

from typing import Generic, Protocol, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class RelaxedGaussianObservationProtocol(Protocol, Generic[Array]):
    """What the criteria read from a relaxed linear-Gaussian observation
    of a target t through data z at design weights w.

    pyapprox.inverse.joint_gaussian.LinearGaussianObservation satisfies
    it; the criteria name only these methods, so they import nothing from
    the inverse package.
    """

    def bkd(self) -> Backend[Array]:
        """The computational backend."""
        ...

    def check_target_rank(self) -> None:
        """Raise if log-determinant criteria are meaningless for this
        target (its moments sampled with too few samples)."""
        ...

    def covariance(self) -> Array:
        """The posterior covariance ``Gamma_t|z``. Shape: (n_t, n_t)"""
        ...

    def covariance_vjp(self, cov_bar: Array) -> Tuple[Array, Array]:
        """Gradients in ``w`` and ``nu`` of ``<cov_bar, Gamma_t|z>``, each
        of shape (d, 1)."""
        ...

    def logdet_zz(self) -> Array:
        """``log det Gamma_zz``. Shape: (1,)"""
        ...

    def logdet_zz_given_t(self) -> Array:
        """``log det Gamma_zz|t``. Shape: (1,)"""
        ...

    def logdet_zz_gradient(self) -> Tuple[Array, Array]:
        """Gradients of ``log det Gamma_zz`` in ``w`` and ``nu``, each
        (d, 1)."""
        ...

    def logdet_zz_given_t_gradient(self) -> Tuple[Array, Array]:
        """Gradients of ``log det Gamma_zz|t`` in ``w`` and ``nu``, each
        (d, 1)."""
        ...


@runtime_checkable
class GaussianDesignCriterionProtocol(Protocol, Generic[Array]):
    """A criterion to minimize over designs.

    Methods
    -------
    value(observation)
        The criterion. Shape: (1,)
    gradient(observation)
        Its gradients with respect to ``w`` and ``nu``, each (d, 1).
    """

    def value(self, observation: RelaxedGaussianObservationProtocol[Array]) -> Array:
        """The criterion at the observation's weights. Shape: (1,)"""
        ...

    def gradient(
        self, observation: RelaxedGaussianObservationProtocol[Array]
    ) -> Tuple[Array, Array]:
        """Gradients with respect to ``w`` and ``nu``, each of shape (d, 1)."""
        ...
