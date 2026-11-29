"""Producers for scipy-optimizer regression tests.

Each class keeps its real ``def jacobian`` / ``def hvp`` methods (they
carry call-count instrumentation) and declares them to consumers through
a ``derivatives()`` bundle, exercised purely via the public
bind()/minimize() API.
"""

import math
from typing import Any, Callable, Generic, List, Tuple, TypeVar

from pyapprox.functions.derivatives import Derivatives, InexactSuite
from pyapprox.functions.needs import Needs
from pyapprox.linalg.backend_dense import BackendVectorSpace
from pyapprox.optimization.backend_objective import BackendObjective, BackendPoint
from pyapprox.optimization.minimize.iteration import IterationInfo, stopped_message
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.points import PointCapabilities
from pyapprox.util.backends.protocols import Array, Backend


class QuadraticNoDerivatives(Generic[Array]):
    """f(x) = sum_i (x_i - c_i)^2 — value only (finite-difference path)."""

    def __init__(self, bkd: Backend[Array], center: List[float]) -> None:
        self._bkd = bkd
        self._center = bkd.asarray(center)[:, None]
        self._nvars = len(center)
        # Subclasses with derivative capability overwrite this.
        self._derivs: Derivatives[Array] = Derivatives.none()

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        shifted = samples - self._center
        return self._bkd.sum(shifted * shifted, axis=0)[None, :]


class QuadraticWithJacobian(QuadraticNoDerivatives[Array]):
    """Adds an analytic jacobian and counts its invocations."""

    def __init__(self, bkd: Backend[Array], center: List[float]) -> None:
        super().__init__(bkd, center)
        self.njacobian_calls = 0
        self._derivs = Derivatives.first_order(jacobian=self.jacobian)

    def jacobian(self, sample: Array) -> Array:
        self.njacobian_calls += 1
        return ((sample - self._center) * 2.0).T


class QuadraticWithJacobianAndHVP(QuadraticWithJacobian[Array]):
    """Adds an analytic hvp; records the dtype of every incoming vec.

    scipy's trust-constr probes hessp with an int8 vector during setup;
    the optimizer stack must coerce it to double BEFORE it reaches the
    producer. ``foreign_vec_dtypes`` stays empty when that holds.
    """

    def __init__(self, bkd: Backend[Array], center: List[float]) -> None:
        super().__init__(bkd, center)
        self.nhvp_calls = 0
        self.foreign_vec_dtypes: List[Any] = []
        self._derivs = Derivatives.second_order(jacobian=self.jacobian, hvp=self.hvp)

    def hvp(self, sample: Array, vec: Array) -> Array:
        self.nhvp_calls += 1
        if vec.dtype != self._bkd.real_dtype():
            self.foreign_vec_dtypes.append(vec.dtype)
        return vec * 2.0


class InexactQuadratic(QuadraticWithJacobian[Array]):
    """``QuadraticWithJacobian`` with an inexact suite whose error is set by
    the tolerance: ``e(tol) = 0.5 min(tol, 1)``, added to the value as
    ``e cos(5 sum_i x_i)`` and to every jacobian entry as ``e / (2 sqrt(n))``
    (so the gradient error's norm is ``e / 2``). Records every tolerance
    asked and counts the suite's calls.

    ``with_jacobian=False`` leaves the suite's jacobian out.
    """

    def __init__(
        self, bkd: Backend[Array], center: List[float], with_jacobian: bool = True
    ) -> None:
        super().__init__(bkd, center)
        self.value_tols: List[float] = []
        self.gradient_tols: List[float] = []
        suite = InexactSuite(
            value=self.inexact_value,
            jacobian=self.inexact_jacobian if with_jacobian else None,
        )
        self._derivs = Derivatives.first_order(jacobian=self.jacobian).with_(
            inexact=suite
        )

    @staticmethod
    def error(tol: float) -> float:
        """The size of the error at tolerance ``tol``."""
        return 0.5 * min(tol, 1.0)

    def inexact_value(self, sample: Array, tol: float) -> Array:
        self.value_tols.append(tol)
        bkd = self._bkd
        wave = bkd.cos(5.0 * bkd.sum(sample, axis=0))[None, :]
        return self(sample) + self.error(tol) * wave

    def inexact_jacobian(self, sample: Array, tol: float) -> Array:
        self.gradient_tols.append(tol)
        shift = self.error(tol) / (2.0 * math.sqrt(self._nvars))
        return self.jacobian(sample) + shift


class Rosenbrock(Generic[Array]):
    """The n-variable Rosenbrock function, minimum 0 at x = (1, ..., 1),
    with an analytic jacobian and hvp written in backend operations."""

    def __init__(self, bkd: Backend[Array], nvars: int) -> None:
        self._bkd = bkd
        self._nvars = nvars
        self._derivs = Derivatives.second_order(jacobian=self.jacobian, hvp=self.hvp)

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        lo, hi = samples[:-1], samples[1:]
        terms = 100.0 * (hi - lo**2) ** 2 + (1.0 - lo) ** 2
        return self._bkd.sum(terms, axis=0)[None, :]

    def jacobian(self, sample: Array) -> Array:
        bkd = self._bkd
        lo, hi = sample[:-1, 0], sample[1:, 0]
        first = -400.0 * lo * (hi - lo**2) - 2.0 * (1.0 - lo)
        second = 200.0 * (hi - lo**2)
        grad = bkd.concatenate([first, bkd.zeros((1,))]) + bkd.concatenate(
            [bkd.zeros((1,)), second]
        )
        return grad[None, :]

    def hvp(self, sample: Array, vec: Array) -> Array:
        bkd = self._bkd
        lo, hi = sample[:-1, 0], sample[1:, 0]
        vlo, vhi = vec[:-1, 0], vec[1:, 0]
        diag = 1200.0 * lo**2 - 400.0 * hi + 2.0
        off = -400.0 * lo
        hv = bkd.concatenate([diag * vlo + off * vhi, bkd.zeros((1,))])
        hv = hv + bkd.concatenate([bkd.zeros((1,)), off * vlo + 200.0 * vhi])
        return hv[:, None]


class CountingObjective(Generic[Array]):
    """A backend objective that records the needs of every point opened."""

    def __init__(self, inner: BackendObjective[Array]) -> None:
        self._inner = inner
        self.opened: List[Needs] = []

    def space(self) -> BackendVectorSpace[Array]:
        return self._inner.space()

    def capabilities(self) -> PointCapabilities:
        return self._inner.capabilities()

    def at(self, x: Array, needs: Needs) -> BackendPoint[Array]:
        self.opened.append(needs)
        return self._inner.at(x, needs)


class CallbackRecorder(Generic[Array]):
    """An iteration callback keeping every report."""

    def __init__(self) -> None:
        self.infos: List[IterationInfo[Array]] = []

    def __call__(self, info: IterationInfo[Array]) -> None:
        self.infos.append(info)

    def iterates(self) -> List[Array]:
        """Every report's iterate; fails the test when a report has none."""
        iterates = [info.x for info in self.infos]
        present = [x for x in iterates if x is not None]
        assert len(present) == len(iterates), "a report carries no iterate"
        return present


class StopAt(Generic[Array]):
    """A stop test that says stop at iteration ``nit`` and records every
    report it was asked about."""

    def __init__(self, nit: int) -> None:
        self._nit = nit
        self.infos: List[IterationInfo[Array]] = []

    def __call__(self, info: IterationInfo[Array]) -> bool:
        self.infos.append(info)
        return info.nit >= self._nit


class _VersionedPoint(Generic[Array]):
    """A point of ``VersionedObjective``: refuses derivatives once a later
    point has moved the model, as a solve-backed point does."""

    def __init__(
        self, owner: "VersionedObjective[Array]", inner: BackendPoint[Array]
    ) -> None:
        self._owner, self._inner = owner, inner
        self._version = owner.version()

    def x(self) -> Array:
        return self._inner.x()

    def is_current(self) -> bool:
        return self._version == self._owner.version()

    def _refuse_stale(self) -> None:
        if not self.is_current():
            raise ValueError("stale point: the model moved since it was opened")

    def value(self) -> Array:
        self._refuse_stale()
        return self._inner.value()

    def gradient(self) -> Array:
        self._refuse_stale()
        return self._inner.gradient()

    def hvp(self, vecs: Array) -> Array:
        self._refuse_stale()
        return self._inner.hvp(vecs)


class VersionedObjective(Generic[Array]):
    """A backend objective whose model moves on every point opened, so only
    the newest point is current: the staleness of a PDE-backed objective.

    ``reopens`` counts Hessian points opened at an iterate a Hessian point
    was already opened at (an x comparison, acceptable in a test).
    """

    def __init__(self, inner: BackendObjective[Array], bkd: Backend[Array]) -> None:
        self._inner, self._bkd = inner, bkd
        self._version = 0
        self._hvp_xs: List[Tuple[float, ...]] = []
        self.reopens = 0

    def version(self) -> int:
        return self._version

    def space(self) -> BackendVectorSpace[Array]:
        return self._inner.space()

    def capabilities(self) -> PointCapabilities:
        return self._inner.capabilities()

    def at(self, x: Array, needs: Needs) -> _VersionedPoint[Array]:
        self._version += 1
        if needs.hvp:
            key = tuple(float(v) for v in self._bkd.to_numpy(x[:, 0]))
            if key in self._hvp_xs:
                self.reopens += 1
            self._hvp_xs.append(key)
        return _VersionedPoint(self, self._inner.at(x, needs))


class SumConstraint(Generic[Array]):
    """Constraint lb <= sum_i x_i <= ub — value only."""

    def __init__(self, bkd: Backend[Array], nvars: int, lb: float, ub: float) -> None:
        self._bkd = bkd
        self._nvars = nvars
        # constraint bounds are 1D (nqoi,) per the existing convention
        self._lb = bkd.asarray([lb])
        self._ub = bkd.asarray([ub])
        # Subclasses with derivative capability overwrite this.
        self._derivs: Derivatives[Array] = Derivatives.none()

    def derivatives(self) -> Derivatives[Array]:
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return self._bkd.sum(samples, axis=0)[None, :]

    def lb(self) -> Array:
        return self._lb

    def ub(self) -> Array:
        return self._ub


class SumConstraintWithJacobian(SumConstraint[Array]):
    """Adds the analytic (constant) jacobian."""

    def __init__(self, bkd: Backend[Array], nvars: int, lb: float, ub: float) -> None:
        super().__init__(bkd, nvars, lb, ub)
        self.njacobian_calls = 0
        self._derivs = Derivatives.first_order(jacobian=self.jacobian)

    def jacobian(self, sample: Array) -> Array:
        self.njacobian_calls += 1
        return self._bkd.ones((1, self._nvars))


class SumConstraintWithJacobianAndWHVP(SumConstraintWithJacobian[Array]):
    """Adds the (zero) weighted Hessian-vector product of a linear map and
    records the dtypes of incoming vec/weights (int8-probe regression)."""

    def __init__(self, bkd: Backend[Array], nvars: int, lb: float, ub: float) -> None:
        super().__init__(bkd, nvars, lb, ub)
        self.nwhvp_calls = 0
        self.foreign_dtypes: List[Any] = []
        self._derivs = Derivatives.second_order_weighted(
            jacobian=self.jacobian, whvp=self.whvp
        )

    def whvp(self, sample: Array, vec: Array, weights: Array) -> Array:
        self.nwhvp_calls += 1
        for array in (vec, weights):
            if array.dtype != self._bkd.real_dtype():
                self.foreign_dtypes.append(array.dtype)
        return vec * 0.0


_M = TypeVar("_M")


def assert_stops_at(
    run: Callable[..., OptimizerResult[Array, _M]], nit: int
) -> List[IterationInfo[Array]]:
    """Run ``run(callback=..., stop=...)`` with a stop test ending it at
    iteration ``nit``; check the run ends there, reports a stop (not
    success) and asked the stop test about each iteration the callback
    heard, with the same reports. Returns the callback's reports."""
    recorder: CallbackRecorder[Array] = CallbackRecorder()
    stop: StopAt[Array] = StopAt(nit)
    result = run(callback=recorder, stop=stop)
    assert result.nit() == nit, (result.nit(), result.message())
    assert not result.success()
    assert result.message() == stopped_message(nit)
    assert [info.nit for info in stop.infos] == list(range(1, nit + 1))
    assert [info.nit for info in recorder.infos] == list(range(1, nit + 1))
    assert [info.value for info in stop.infos] == [
        info.value for info in recorder.infos
    ]
    return recorder.infos
