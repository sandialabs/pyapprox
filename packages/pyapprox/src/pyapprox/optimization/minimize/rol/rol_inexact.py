"""What ROL's inexact trust region calls for the objective: points that
take ROL's tolerance, and the ``pyrol.Objective`` over them."""

import functools
from typing import Generic, Protocol, TypeVar, runtime_checkable

from pyapprox.optimization.minimize.rol.rol_update import HeldPoints
from pyapprox.optimization.minimize.rol.rol_vector import RolVector, RolVectors
from pyapprox.optimization.points import PointObjectiveProtocol
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol.ROL import UpdateType
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err

V = TypeVar("V")
V_co = TypeVar("V_co", covariant=True)
A_co = TypeVar("A_co", covariant=True)


@runtime_checkable
class InexactPointProtocol(Protocol[V_co, A_co]):
    """A scalar objective opened at one iterate, evaluated to the
    tolerance each request asks. ROL treats a tolerance of 1e300 or more
    as any accuracy."""

    def x(self) -> V_co:
        """The iterate, a copy taken when the point was opened."""
        ...

    def value(self, tol: float) -> A_co:
        """The value to within ``tol``, a scalar of the design space."""
        ...

    def gradient(self, tol: float) -> V_co:
        """The gradient to within ``tol``, a vector of the design space."""
        ...

    def is_current(self) -> bool:
        """Whether what the point holds still belongs to its objective."""
        ...


@runtime_checkable
class InexactPointObjectiveProtocol(PointObjectiveProtocol[V, A_co], Protocol[V, A_co]):
    """An exact point objective that also opens points evaluated to a
    requested accuracy."""

    def inexact_gradient(self) -> bool:
        """Whether an inexact point can give its gradient."""
        ...

    def at_inexact(self, x: V) -> InexactPointProtocol[V, A_co]:
        """Open an inexact point at ``x``."""
        ...


class BackendRolInexactObjective(pyrol.Objective, Generic[Array]):
    """ROL's objective in inexact mode: ROL's ``tol`` reaches each point.

    ROL's vectors are its C++ doubles; each evaluation reads its iterate as
    a new backend column and writes the gradient into ROL's output vector
    (see :class:`~pyapprox.optimization.minimize.rol.rol_vector.RolVectors`).

    Points are held by the roles of
    :class:`~pyapprox.optimization.minimize.rol.rol_update.HeldPoints`, as
    for the exact objective; ROL's inexact trust region also re-evaluates
    the value at the accepted iterate without announcing it, which reads
    the point held for it. A held point that is no longer current is
    reopened at its own iterate.

    The objective's inexact points must give a gradient: ROL's
    finite-difference gradient divides each value's error, up to ``tol``,
    by a step near the square root of machine precision (probed: a
    value-only quadratic stopped at its iteration limit 0.75 from the
    optimum). Hessian products are ROL's finite difference of the
    gradient.

    Parameters
    ----------
    objective : InexactPointObjectiveProtocol
        The objective, on backend columns of shape ``(nvars, 1)``.
    bkd : Backend
        The backend of the objective's columns.

    Raises
    ------
    ValueError
        If the objective's inexact points give no gradient.
    """

    def __init__(
        self,
        objective: InexactPointObjectiveProtocol[Array, Array],
        bkd: Backend[Array],
    ) -> None:
        if not objective.inexact_gradient():
            raise ValueError(
                "the objective's inexact points give no gradient, and ROL's "
                "finite-difference gradient of inexact values is unusable"
            )
        super().__init__()
        self._objective, self._bkd = objective, bkd
        self._vectors = RolVectors(bkd)
        self._held: HeldPoints[InexactPointProtocol[Array, Array]] = HeldPoints()

    def _open(self, x: RolVector) -> InexactPointProtocol[Array, Array]:
        return self._objective.at_inexact(self._vectors.column(x))

    def _point(self, x: RolVector) -> InexactPointProtocol[Array, Array]:
        point = self._held.current()
        if point is None:
            point = self._open(x)
        elif not point.is_current():
            point = self._objective.at_inexact(point.x())
        self._held.replace_current(point)
        return point

    def update(self, x: RolVector, type: UpdateType, iter: int) -> None:
        self._held.update(type, functools.partial(self._open, x))

    def value(self, x: RolVector, tol: float) -> float:
        return self._bkd.to_float(self._point(x).value(tol)[0, 0])

    def gradient(self, g: RolVector, x: RolVector, tol: float) -> None:
        self._vectors.write(g, self._point(x).gradient(tol))

    def hessVec(self, hv: RolVector, v: RolVector, x: RolVector, tol: float) -> None:
        # ROL's finite difference of the gradient. This call must stay in
        # this method's own body: pybind11 runs the C++ base, rather than
        # this override again, only when the caller's frame is the override
        # itself (same name, same self); from a helper it recurses.
        pyrol.Objective.hessVec(self, hv, v, x, tol)
