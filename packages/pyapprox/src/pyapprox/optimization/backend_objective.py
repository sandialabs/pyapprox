"""Points of an objective given as a function of backend sample columns."""

from typing import Generic, Optional

from pyapprox.functions._field_types import (
    HVPFn,
    JacobianFn,
    validate_sample,
    validate_samples,
)
from pyapprox.functions.needs import Needs
from pyapprox.functions.protocols.objective import ObjectiveProtocol
from pyapprox.linalg.backend_dense import BackendVectorSpace, backend_dtype_name
from pyapprox.linalg.operators.descriptor import SpaceDescriptor
from pyapprox.optimization.points import PointCapabilities
from pyapprox.util.backends.protocols import Array


class BackendPoint(Generic[Array]):
    """An :class:`BackendObjective` opened at one sample.

    Each quantity is computed when first asked and kept for this point
    only. The point holds no solver state, so it is always current.
    """

    def __init__(
        self,
        objective: ObjectiveProtocol[Array],
        jacobian: Optional[JacobianFn[Array]],
        hvp: Optional[HVPFn[Array]],
        x: Array,
        needs: Needs,
    ) -> None:
        self._objective, self._jacobian, self._hvp = objective, jacobian, hvp
        self._x, self._needs = x, needs
        self._value: Optional[Array] = None
        self._gradient: Optional[Array] = None

    def _refuse_undeclared(self, declared: bool, what: str) -> None:
        if not declared:
            raise ValueError(
                f"{what} was not declared in this point's needs {self._needs}"
            )

    def x(self) -> Array:
        """The sample. Shape: ``(nvars, 1)``."""
        return self._x

    def value(self) -> Array:
        """The objective's value. Shape: ``(1, 1)``."""
        self._refuse_undeclared(self._needs.value, "the value")
        if self._value is None:
            self._value = self._objective(self._x)
        return self._value

    def gradient(self) -> Array:
        """The gradient. Shape: ``(nvars, 1)``."""
        self._refuse_undeclared(self._needs.gradient, "the gradient")
        if self._gradient is None:
            # A declared gradient implies a jacobian: ``at`` checked it.
            jacobian = self._jacobian
            if jacobian is None:
                raise RuntimeError("objective has no jacobian")
            self._gradient = jacobian(self._x).T
        return self._gradient

    def hvp(self, vecs: Array) -> Array:
        """The Hessian applied to each column of ``vecs``. Shape:
        ``(nvars, ncols)``."""
        self._refuse_undeclared(self._needs.hvp, "a Hessian-vector product")
        hvp = self._hvp
        if hvp is None:
            raise RuntimeError("objective has no hvp")
        validate_samples(self._objective.nvars(), vecs)
        bkd = self._objective.bkd()
        return bkd.hstack(
            [hvp(self._x, vecs[:, k : k + 1]) for k in range(vecs.shape[1])]
        )

    def is_current(self) -> bool:
        """Always True: the point holds no solver state."""
        return True


class BackendObjective(Generic[Array]):
    """A scalar :class:`~pyapprox.functions.protocols.objective.ObjectiveProtocol`
    whose points an optimizer opens.

    The design space is backend columns of shape ``(nvars, ncols)``; the
    gradient is the transposed jacobian and Hessian products come from the
    objective's ``Derivatives`` bundle.

    Parameters
    ----------
    objective : ObjectiveProtocol
        The objective, with ``nqoi() == 1``.

    Raises
    ------
    TypeError
        If ``objective`` does not satisfy ``ObjectiveProtocol``.
    ValueError
        If ``objective.nqoi()`` is not 1.
    """

    def __init__(self, objective: ObjectiveProtocol[Array]) -> None:
        if not isinstance(objective, ObjectiveProtocol):
            raise TypeError(
                "objective must satisfy ObjectiveProtocol, got "
                f"{type(objective).__name__}"
            )
        if objective.nqoi() != 1:
            raise ValueError(f"objective must have nqoi 1, got {objective.nqoi()}")
        bkd = objective.bkd()
        self._objective = objective
        self._space = BackendVectorSpace(
            SpaceDescriptor("design", objective.nvars(), backend_dtype_name(bkd)),
            bkd,
        )
        derivatives = objective.derivatives()
        self._jacobian = derivatives.jacobian
        self._hvp = derivatives.resolved_hvp(1, bkd)
        self._capabilities = PointCapabilities(
            gradient=self._jacobian is not None, hvp=self._hvp is not None
        )

    def space(self) -> BackendVectorSpace[Array]:
        """The design space: columns of ``nvars`` entries."""
        return self._space

    def capabilities(self) -> PointCapabilities:
        """A gradient when the bundle has a jacobian; Hessian products when
        it has an hvp (or a whvp, as ``nqoi`` is 1)."""
        return self._capabilities

    def at(self, x: Array, needs: Needs) -> BackendPoint[Array]:
        """Open a point at a copy of ``x``, shape ``(nvars, 1)``.

        Raises
        ------
        ValueError
            If ``x`` has the wrong shape, or ``needs`` asks for more than
            :meth:`capabilities` covers.
        """
        validate_sample(self._objective.nvars(), x)
        if not self._capabilities.covers(needs):
            raise ValueError(
                f"needs {needs} exceed this objective's capabilities "
                f"{self._capabilities}"
            )
        bkd = self._objective.bkd()
        return BackendPoint(
            self._objective, self._jacobian, self._hvp, bkd.copy(x), needs
        )
