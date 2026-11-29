"""What ROL calls for the objective: a ``pyrol.Objective`` over points."""

import functools

from pyapprox.functions.needs import Needs
from pyapprox.optimization.minimize.rol.rol_update import (
    BackendVectorReader,
    HeldPoints,
)
from pyapprox.optimization.points import PointObjectiveProtocol, PointProtocol
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol.ROL import UpdateType
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


class BackendRolObjective(pyrol.Objective, BackendVectorReader[Array]):
    """ROL's objective, opening a point at each iterate ROL announces.

    ROL announces every iterate through ``update(x, type, iter)`` before it
    evaluates there; the value, gradient and Hessian products read the
    point held for the latest announcement, by the roles of
    :class:`~pyapprox.optimization.minimize.rol.rol_update.HeldPoints`.

    A held point that is no longer current is reopened at its own iterate,
    and an evaluation with no point held opens one at the given vector.
    Nothing compares iterates. Every point is opened with the same needs,
    all the objective can give, since ROL may ask for a gradient at a Temp
    point (a finite-difference Hessian product).

    A missing gradient or Hessian product falls back to ROL's
    finite-difference default. A missing Hessian product without a gradient
    raises instead: ROL's finite-difference Hessian product of its
    finite-difference gradient is unusable. ROL's ``tol`` is ignored: this
    objective evaluates exactly.

    Parameters
    ----------
    objective : PointObjectiveProtocol
        The objective, on backend columns of shape ``(nvars, 1)``.
    bkd : Backend
        The backend of the objective's columns.
    """

    def __init__(
        self, objective: PointObjectiveProtocol[Array, Array], bkd: Backend[Array]
    ) -> None:
        super().__init__()
        capabilities = objective.capabilities()
        self._objective, self._bkd = objective, bkd
        self._has_gradient = capabilities.gradient
        self._has_hvp = capabilities.hvp
        self._needs = Needs(gradient=capabilities.gradient, hvp=capabilities.hvp)
        self._held: HeldPoints[PointProtocol[Array, Array]] = HeldPoints()

    def _open(self, x: pyrol.Vector) -> PointProtocol[Array, Array]:
        return self._objective.at(self._vector(x).column(), self._needs)

    def _point(self, x: pyrol.Vector) -> PointProtocol[Array, Array]:
        point = self._held.current()
        if point is None:
            point = self._open(x)
        elif not point.is_current():
            point = self._objective.at(point.x(), self._needs)
        self._held.replace_current(point)
        return point

    def update(self, x: pyrol.Vector, type: UpdateType, iter: int) -> None:
        self._held.update(type, functools.partial(self._open, x))

    def value(self, x: pyrol.Vector, tol: float) -> float:
        return self._bkd.to_float(self._point(x).value()[0, 0])

    def gradient(self, g: pyrol.Vector, x: pyrol.Vector, tol: float) -> None:
        if self._has_gradient:
            self._vector(g).set_column(self._point(x).gradient())
        else:
            # ROL's finite-difference gradient. This call must stay in this
            # method's own body: pybind11 runs the C++ base, rather than this
            # override again, only when the caller's frame is the override
            # itself (same name, same self); from a helper it recurses.
            pyrol.Objective.gradient(self, g, x, tol)

    def hessVec(
        self, hv: pyrol.Vector, v: pyrol.Vector, x: pyrol.Vector, tol: float
    ) -> None:
        if self._has_hvp:
            product = self._point(x).hvp(self._vector(v).column())
            self._vector(hv).set_column(product)
        elif self._has_gradient:
            # ROL's finite difference of the gradient; inline for the same
            # reason as in gradient.
            pyrol.Objective.hessVec(self, hv, v, x, tol)
        else:
            raise ValueError(
                "the objective's points give neither a gradient nor Hessian "
                "products, and ROL's finite-difference Hessian product of its "
                "finite-difference gradient is unusable: choose a step that "
                'does not apply the Hessian (e.g. "General" / "Secant" / '
                '"Use as Hessian" true)'
            )
