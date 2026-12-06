"""Reweight a pushed-forward reference rule to integrate against a target.

A reference rule (points uᵢ, probability weights wᵢ for a reference
measure μ with density ρ) mapped by a transform T integrates against
T#μ. To integrate against a target ν with Lebesgue density q instead,
change variables in reference coordinates::

    ∫ f dν = ∫ f(T(u)) w(u) dμ(u),   w(u) = q(T(u)) |det DT(u)| / ρ(u)

Each factor comes from the one object that knows it: the target's
density, the transform's Jacobian, and the reference density, which the
caller evaluates at the points because the caller chose the rule.
:func:`change_of_measure` returns the points T(uᵢ) and weights
wᵢ w(uᵢ), whose weights sum to about ν(Ω) (the area, for the Lebesgue
measure).

Accuracy: when ``w`` is constant (an affine map of a uniform reference)
the rule keeps its polynomial exactness and the reweighting is a scaling
by the volume. Otherwise accuracy depends on the smoothness of f·w. The
target must be supported inside T(support of μ); that is not checked.
Whether the transform suits the rule's points is the caller's choice; it
is not checked either.
"""

from typing import Generic, Protocol, Tuple, runtime_checkable

from pyapprox.quadrature.pushforward import CubatureTransformProtocol
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class TargetDensityProtocol(Protocol, Generic[Array]):
    """A target measure with a Lebesgue density on the physical domain."""

    def log_density(self, samples: Array) -> Array:
        """Return the log density at physical points (nvars, n); shape (1, n)."""
        ...


@runtime_checkable
class JacobianTransformProtocol(
    CubatureTransformProtocol[Array], Protocol, Generic[Array]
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


def change_of_measure(
    points: Array,
    weights: Array,
    reference_log_density: Array,
    transform: JacobianTransformProtocol[Array],
    target: TargetDensityProtocol[Array],
) -> Tuple[Array, Array]:
    """Map a reference rule by ``transform`` and reweight it for ``target``.

    Parameters
    ----------
    points : Array
        Reference points uᵢ. Shape: (nvars, nsamples)
    weights : Array
        Probability weights wᵢ for the reference measure. Shape: (nsamples,)
    reference_log_density : Array
        log ρ(uᵢ), the reference measure's Lebesgue log density at the
        points. Shape: (1, nsamples)
    transform : JacobianTransformProtocol[Array]
        Maps reference points to the physical domain and states its
        Jacobian.
    target : TargetDensityProtocol[Array]
        The measure to integrate against.

    Returns
    -------
    points : Array
        Physical points T(uᵢ). Shape: (nvars, nsamples)
    weights : Array
        wᵢ q(T(uᵢ)) |det DT(uᵢ)| / ρ(uᵢ). Shape: (nsamples,)

    Raises
    ------
    TypeError
        If ``transform`` or ``target`` does not satisfy its protocol.
    ValueError
        If the arrays' shapes disagree with each other or with the
        transform's number of variables.
    """
    if not isinstance(transform, JacobianTransformProtocol):
        raise TypeError(
            "transform must satisfy JacobianTransformProtocol, "
            f"got {type(transform).__name__}"
        )
    if not isinstance(target, TargetDensityProtocol):
        raise TypeError(
            f"target must satisfy TargetDensityProtocol, got {type(target).__name__}"
        )
    if points.ndim != 2 or points.shape[0] != transform.nvars():
        raise ValueError(
            f"points must have shape ({transform.nvars()}, n), "
            f"got {tuple(points.shape)}"
        )
    nsamples = points.shape[1]
    if weights.shape != (nsamples,):
        raise ValueError(
            f"weights must have shape ({nsamples},), got {tuple(weights.shape)}"
        )
    if reference_log_density.shape != (1, nsamples):
        raise ValueError(
            f"reference_log_density must have shape (1, {nsamples}), "
            f"got {tuple(reference_log_density.shape)}"
        )
    bkd = transform.bkd()
    samples = transform.map_from_canonical(points)
    log_ratio = (
        target.log_density(samples)
        + transform.log_abs_det_jacobian(points)
        - reference_log_density
    )
    return samples, weights * bkd.exp(bkd.flatten(log_ratio))
