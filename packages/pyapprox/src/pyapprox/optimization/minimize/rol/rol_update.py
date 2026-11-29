"""Points held by the role ROL gives each iterate it announces."""

from typing import Callable, Generic, Optional, TypeVar

from pyapprox.optimization.minimize.rol.rol_vector import BackendRolVector
from pyapprox.util.backends.protocols import Array
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol.ROL import UpdateType
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err

P = TypeVar("P")

# pyrol replaces each class of its ROL module, UpdateType included, by a
# tracking subclass; the values ROL passes are of the original class.
_UPDATE_TYPE = type(UpdateType.Initial)


class BackendVectorReader(Generic[Array]):
    """For the adapters ROL calls with vectors: each vector ROL passes is
    one of the backend vectors it was given, or a clone of one."""

    def _vector(self, vector: pyrol.Vector) -> BackendRolVector[Array]:
        """``vector`` as a backend vector.

        Raises
        ------
        TypeError
            If ``vector`` is not a ``BackendRolVector``.
        """
        if not isinstance(vector, BackendRolVector):
            raise TypeError(f"expected a BackendRolVector, got {type(vector).__name__}")
        held: BackendRolVector[Array] = vector
        return held


class HeldPoints(Generic[P]):
    """The points of an objective or a constraint, held by the role ROL's
    ``update(x, type, iter)`` gives each iterate.

    - Initial: opens the current point, which is also the accepted one
      (ROL's augmented Lagrangian sends one per outer iteration).
    - Trial: opens the current point (a line search backtracks with
      repeated Trials).
    - Accept: the current point becomes the accepted one; nothing opens.
    - Temp: opens a throwaway current point; the first of a run of Temps
      keeps the point before it (ROL's derivative checks send Temps before
      any Initial, when there is none).
    - Revert: after Temps (ROL's finite differences end with one), back to
      the point before them; otherwise (a rejected trust-region step) back
      to the accepted point.

    Nothing compares iterates: ROL evaluates at the iterate it announced
    last, or, once (the augmented Lagrangian's first constraint value),
    before any announcement, when no point is held.
    """

    def __init__(self) -> None:
        self._current: Optional[P] = None
        self._accepted: Optional[P] = None
        self._before_temp: Optional[P] = None
        self._in_temp = False

    def current(self) -> Optional[P]:
        """The point for the iterate announced last, if one is held."""
        return self._current

    def replace_current(self, point: P) -> None:
        """Hold ``point`` for the iterate announced last (a reopened point,
        or the first one opened when none was held)."""
        self._current = point

    def update(self, type: UpdateType, open_point: Callable[[], P]) -> None:
        """Apply ROL's update ``type``, opening a point with ``open_point``
        when the role asks for one.

        Raises
        ------
        TypeError
            If ``type`` is not a ROL ``UpdateType`` (the legacy boolean
            update).
        """
        if not isinstance(type, _UPDATE_TYPE):
            raise TypeError(
                f"update type must be a ROL UpdateType, got {type!r}: the "
                "legacy boolean update is not supported"
            )
        if type == UpdateType.Temp:
            if not self._in_temp:
                self._before_temp, self._in_temp = self._current, True
            self._current = open_point()
            return
        if type == UpdateType.Revert:
            self._current = self._before_temp if self._in_temp else self._accepted
        elif type == UpdateType.Accept:
            self._accepted = self._current
        else:
            self._current = open_point()
            if type == UpdateType.Initial:
                self._accepted = self._current
        self._before_temp, self._in_temp = None, False
