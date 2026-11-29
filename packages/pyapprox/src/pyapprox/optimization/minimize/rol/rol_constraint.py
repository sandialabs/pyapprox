"""What ROL calls for a nonlinear constraint: a ``pyrol.Constraint``."""

import functools
from typing import Generic, Optional

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.minimize.rol.rol_update import (
    BackendVectorReader,
    HeldPoints,
)
from pyapprox.util.backends.protocols import Array
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol.ROL import UpdateType
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


class _ConstraintPoint(Generic[Array]):
    """A constraint at one iterate: its shifted value and its Jacobian,
    each computed when first asked."""

    def __init__(
        self,
        constraint: NonlinearConstraintProtocol[Array],
        shift: Array,
        x: Array,
    ) -> None:
        self._constraint, self._shift, self._x = constraint, shift, x
        self._value: Optional[Array] = None
        self._jacobian: Optional[Array] = None

    def x(self) -> Array:
        return self._x

    def value(self) -> Array:
        if self._value is None:
            self._value = self._constraint(self._x) - self._shift
        return self._value

    def jacobian(self) -> Array:
        if self._jacobian is None:
            jacobian = self._constraint.derivatives().jacobian
            if jacobian is None:
                raise RuntimeError("constraint has no jacobian")
            self._jacobian = jacobian(self._x)
        return self._jacobian


class BackendRolConstraint(pyrol.Constraint, BackendVectorReader[Array]):
    """ROL's constraint ``c(x) - shift`` over a nonlinear constraint, with
    one point per iterate ROL announces.

    The Jacobian at an iterate is computed once, for all of ROL's Jacobian
    and adjoint products there; points are held by the roles of
    :class:`~pyapprox.optimization.minimize.rol.rol_update.HeldPoints`.
    Capabilities are read once from the constraint's ``Derivatives``
    bundle: a missing Jacobian falls back to ROL's finite-difference
    Jacobian products, a missing weighted Hessian product (``whvp``, or
    ``hvp`` for one output) to ROL's finite difference of the adjoint
    Jacobian product (4% off on a quadratic without a Jacobian, against
    exact with one). ROL's ``tol`` is ignored: this constraint evaluates
    exactly, never through the bundle's inexact suite.

    Parameters
    ----------
    constraint : NonlinearConstraintProtocol
        The constraint, on backend columns of shape ``(nvars, 1)``.
    shift : Array
        Subtracted from the constraint's value: its bounds for an equality
        (ROL's form ``c(x) = 0``), zeros otherwise. Shape: ``(nqoi, 1)``.

    Raises
    ------
    TypeError
        If ``constraint`` does not satisfy ``NonlinearConstraintProtocol``.
    ValueError
        If ``shift`` is not of shape ``(nqoi, 1)``.
    """

    def __init__(
        self, constraint: NonlinearConstraintProtocol[Array], shift: Array
    ) -> None:
        if not isinstance(constraint, NonlinearConstraintProtocol):
            raise TypeError(
                "constraint must satisfy NonlinearConstraintProtocol, got "
                f"{type(constraint).__name__}"
            )
        if tuple(shift.shape) != (constraint.nqoi(), 1):
            raise ValueError(
                f"shift must have shape ({constraint.nqoi()}, 1), got "
                f"{tuple(shift.shape)}"
            )
        super().__init__()
        derivatives = constraint.derivatives()
        self._constraint, self._shift = constraint, shift
        self._has_jacobian = derivatives.jacobian is not None
        self._whvp = derivatives.resolved_whvp(constraint.nqoi())
        self._held: HeldPoints[_ConstraintPoint[Array]] = HeldPoints()

    def _open(self, x: pyrol.Vector) -> _ConstraintPoint[Array]:
        column: Array = self._vector(x).column()
        return _ConstraintPoint(self._constraint, self._shift, column)

    def _point(self, x: pyrol.Vector) -> _ConstraintPoint[Array]:
        point = self._held.current()
        if point is None:
            point = self._open(x)
            self._held.replace_current(point)
        return point

    def update(self, x: pyrol.Vector, type: UpdateType, iter: int) -> None:
        self._held.update(type, functools.partial(self._open, x))

    def value(self, c: pyrol.Vector, x: pyrol.Vector, tol: float) -> None:
        self._vector(c).set_column(self._point(x).value())

    def applyJacobian(
        self, jv: pyrol.Vector, v: pyrol.Vector, x: pyrol.Vector, tol: float
    ) -> None:
        if self._has_jacobian:
            direction: Array = self._vector(v).column()
            self._vector(jv).set_column(self._point(x).jacobian() @ direction)
        else:
            # ROL's finite difference. This call must stay in this method's
            # own body: pybind11 runs the C++ base, rather than this override
            # again, only when the caller's frame is the override itself.
            pyrol.Constraint.applyJacobian(self, jv, v, x, tol)

    def applyAdjointJacobian(
        self, ajv: pyrol.Vector, v: pyrol.Vector, x: pyrol.Vector, tol: float
    ) -> None:
        if self._has_jacobian:
            weights: Array = self._vector(v).column()
            self._vector(ajv).set_column(self._point(x).jacobian().T @ weights)
        else:
            # ROL's finite difference; inline for the reason in applyJacobian.
            pyrol.Constraint.applyAdjointJacobian(self, ajv, v, x, tol)

    def applyAdjointHessian(
        self,
        ahuv: pyrol.Vector,
        u: pyrol.Vector,
        v: pyrol.Vector,
        x: pyrol.Vector,
        tol: float,
    ) -> None:
        whvp = self._whvp
        if whvp is not None:
            weights: Array = self._vector(u).column()
            direction: Array = self._vector(v).column()
            product = whvp(self._point(x).x(), direction, weights)
            self._vector(ahuv).set_column(product)
        else:
            # ROL's finite difference of the adjoint Jacobian product; inline
            # for the reason in applyJacobian.
            pyrol.Constraint.applyAdjointHessian(self, ahuv, u, v, x, tol)
