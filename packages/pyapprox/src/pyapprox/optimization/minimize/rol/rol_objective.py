"""What ROL calls for the objective: a ``pyrol.Objective`` over points."""

from typing import Generic, Optional

import pyrol
from pyrol.pyrol.ROL import UpdateType

from pyapprox.functions.needs import Needs
from pyapprox.optimization.minimize.rol.rol_vector import BackendRolVector
from pyapprox.optimization.points import PointObjectiveProtocol, PointProtocol
from pyapprox.util.backends.protocols import Array, Backend

# pyrol replaces each class of its ROL module, UpdateType included, by a
# tracking subclass; the values ROL passes are of the original class.
_UPDATE_TYPE = type(UpdateType.Initial)


class BackendRolObjective(pyrol.Objective, Generic[Array]):
    """ROL's objective, opening a point at each iterate ROL announces.

    ROL announces every iterate through ``update(x, type, iter)`` before it
    evaluates there; the value, gradient and Hessian products read the
    point held for the latest announcement. Points are held by role:

    - Initial: opens the current point, which is also the accepted one
      (ROL's augmented Lagrangian sends one per outer iteration).
    - Trial: opens the current point (a line search backtracks with
      repeated Trials).
    - Accept: the current point becomes the accepted one; nothing opens.
    - Temp: opens a throwaway current point; the first of a run of Temps
      keeps the point before it.
    - Revert: after Temps (ROL's finite differences end with one), back to
      the point before them; otherwise (a rejected trust-region step) back
      to the accepted point.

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
        self._current: Optional[PointProtocol[Array, Array]] = None
        self._accepted: Optional[PointProtocol[Array, Array]] = None
        self._before_temp: Optional[PointProtocol[Array, Array]] = None
        self._in_temp = False

    @staticmethod
    def _vector(vector: pyrol.Vector) -> "BackendRolVector[Array]":
        if not isinstance(vector, BackendRolVector):
            raise TypeError(f"expected a BackendRolVector, got {type(vector).__name__}")
        backend_vector: BackendRolVector[Array] = vector
        return backend_vector

    def _open(self, x: pyrol.Vector) -> PointProtocol[Array, Array]:
        return self._objective.at(self._vector(x).column(), self._needs)

    def _point(self, x: pyrol.Vector) -> PointProtocol[Array, Array]:
        point = self._current
        if point is None:
            point = self._open(x)
        elif not point.is_current():
            point = self._objective.at(point.x(), self._needs)
        self._current = point
        return point

    def update(self, x: pyrol.Vector, type: UpdateType, iter: int) -> None:
        if not isinstance(type, _UPDATE_TYPE):
            raise TypeError(
                f"update type must be a ROL UpdateType, got {type!r}: the "
                "legacy boolean update is not supported"
            )
        if type == UpdateType.Temp:
            if not self._in_temp:
                self._before_temp, self._in_temp = self._current, True
            self._current = self._open(x)
            return
        if type == UpdateType.Revert:
            self._current = self._before_temp if self._in_temp else self._accepted
        elif type == UpdateType.Accept:
            self._accepted = self._current
        else:
            self._current = self._open(x)
            if type == UpdateType.Initial:
                self._accepted = self._current
        self._before_temp, self._in_temp = None, False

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
