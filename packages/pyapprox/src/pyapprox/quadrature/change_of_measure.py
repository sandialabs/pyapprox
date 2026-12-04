"""Reweight a pushed-forward reference rule to integrate against a target.

A reference rule (points uᵢ, probability weights wᵢ for a reference
measure μ with density ρ) mapped by a transform T integrates against
T#μ. To integrate against a target ν with Lebesgue density q instead,
change variables in reference coordinates::

    ∫ f dν = ∫ f(T(u)) w(u) dμ(u),   w(u) = q(T(u)) |det DT(u)| / ρ(u)

Each factor comes from the one object that knows it: the target's
density, the transform's Jacobian, the reference measure's density.
:class:`ChangeOfMeasure` evaluates ``w`` at the reference points and
returns an ordinary rule with points T(uᵢ) and weights wᵢ w(uᵢ), whose
weights sum to about ν(Ω) (the area, for the Lebesgue measure).

Accuracy: when ``w`` is constant (an affine map of a uniform reference)
the rule keeps its polynomial exactness and the reweighting is a scaling
by the volume. Otherwise accuracy depends on the smoothness of f·w. The
target must be supported inside T(support of μ); that is not checked.

The reference measure must derive from
:class:`~pyapprox.quadrature.measures.ContinuousReferenceMeasure` and the
transform must provide ``log_abs_det_jacobian``; both are checked by
mypy and at construction. A measure without a Lebesgue density cannot be
reweighted this way.
"""

from typing import Callable, Generic, Protocol, Tuple, TypeVar, runtime_checkable

from pyapprox.quadrature.measures import ContinuousReferenceMeasure
from pyapprox.quadrature.pushforward import (
    CubatureTransformProtocol,
    ReferenceRuleProtocol,
)
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend

MC = TypeVar("MC", bound=ContinuousReferenceMeasure)
MC_contra = TypeVar("MC_contra", bound=ContinuousReferenceMeasure, contravariant=True)


@runtime_checkable
class TargetDensityProtocol(Protocol, Generic[Array]):
    """A target measure with a Lebesgue density on the physical domain."""

    def log_density(self, samples: Array) -> Array:
        """Return the log density at physical points (nvars, n); shape (1, n)."""
        ...


@runtime_checkable
class JacobianTransformProtocol(
    CubatureTransformProtocol[Array, MC_contra], Protocol, Generic[Array, MC_contra]
):
    """A cubature transform that also states its Jacobian determinant."""

    def log_abs_det_jacobian(self, samples: Array) -> Array:
        """Return log |det DT| at reference points (nvars, n); shape (1, n)."""
        ...


class Lebesgue(Generic[Array]):
    """The Lebesgue measure as a target: log density 0 everywhere.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def log_density(self, samples: Array) -> Array:
        """Return zeros; shape (1, n)."""
        return self._bkd.zeros((1, samples.shape[1]))

    def __repr__(self) -> str:
        return "Lebesgue()"


class ChangeOfMeasure(Generic[Array, MC]):
    """A pushed-forward reference rule reweighted to integrate against a target.

    Parameters
    ----------
    rule : ReferenceRuleProtocol[Array, MC]
        Reference points and probability weights for a measure with a
        Lebesgue density.
    transform : JacobianTransformProtocol[Array, MC]
        Maps reference points to the physical domain and states its
        Jacobian; must accept the rule's reference measure.
    target : TargetDensityProtocol[Array]
        The measure to integrate against.

    Raises
    ------
    TypeError
        If an argument does not satisfy its protocol, or the rule's
        reference measure has no Lebesgue density or is not accepted by
        the transform.
    ValueError
        If the rule and the transform differ in their number of variables.
    """

    def __init__(
        self,
        rule: ReferenceRuleProtocol[Array, MC],
        transform: JacobianTransformProtocol[Array, MC],
        target: TargetDensityProtocol[Array],
    ) -> None:
        if not isinstance(rule, ReferenceRuleProtocol):
            raise TypeError(
                f"rule must satisfy ReferenceRuleProtocol, got {type(rule).__name__}"
            )
        if not isinstance(transform, JacobianTransformProtocol):
            raise TypeError(
                "transform must satisfy JacobianTransformProtocol, "
                f"got {type(transform).__name__}"
            )
        if not isinstance(target, TargetDensityProtocol):
            raise TypeError(
                "target must satisfy TargetDensityProtocol, "
                f"got {type(target).__name__}"
            )
        if rule.nvars() != transform.nvars():
            raise ValueError(
                f"rule has {rule.nvars()} variables, transform has {transform.nvars()}"
            )
        reference = rule.reference_measure()
        if not isinstance(reference, ContinuousReferenceMeasure):
            raise TypeError(
                "the reference measure must have a Lebesgue density "
                f"(ContinuousReferenceMeasure), got {type(reference).__name__}"
            )
        transform.check_reference(reference)
        bkd = rule.bkd()
        reference_samples, reference_weights = rule()
        samples = transform.map_from_reference(reference_samples)
        log_ratio = (
            target.log_density(samples)
            + transform.log_abs_det_jacobian(reference_samples)
            - reference.log_density(reference_samples, bkd)
        )
        self._bkd = bkd
        self._target = target
        self._samples = samples
        self._weights = reference_weights * bkd.exp(bkd.flatten(log_ratio))

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def measure(self) -> TargetDensityProtocol[Array]:
        """Return the target the rule integrates against."""
        return self._target

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._samples.shape[0]

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return physical points (nvars, nsamples) and weights (nsamples,)."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate ``func`` against the target.

        Parameters
        ----------
        func : Callable[[Array], Array]
            Maps physical points (nvars, nsamples) to values
            (nqoi, nsamples).

        Returns
        -------
        Array
            The estimate. Shape: (nqoi, 1)

        Raises
        ------
        ValueError
            If the values are not (nqoi, nsamples).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return f"ChangeOfMeasure(target={self._target!r}, nsamples={self.nsamples()})"
