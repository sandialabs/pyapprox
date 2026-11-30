"""Loss functions for FunctionTrain fitting.

:class:`FunctionTrainMSELoss` is the loss as a function of the parameters.
:class:`FunctionTrainMSEObjective` is the same loss as an objective an
optimizer opens points of: a point evaluates the cores once and shares
them between the value and the gradient.
"""

from typing import Generic, List, Optional

from pyapprox.functions._field_types import validate_sample
from pyapprox.functions.derivatives import Derivatives
from pyapprox.functions.needs import Needs
from pyapprox.linalg.backend_dense import BackendVectorSpace, backend_dtype_name
from pyapprox.linalg.operators.descriptor import SpaceDescriptor
from pyapprox.optimization.points import PointCapabilities
from pyapprox.surrogates.functiontrain.compute import (
    BasisCache,
    cache_basis_matrices,
    core_values,
    left_products,
    params_vjp,
    right_products,
    sweep_cotangents,
    value_from_left_products,
)
from pyapprox.surrogates.functiontrain.core import FunctionTrainCore
from pyapprox.surrogates.functiontrain.functiontrain import FunctionTrain
from pyapprox.util.backends.protocols import Array, Backend


class _MSEData(Generic[Array]):
    """The fixed training data of an MSE loss and its cached basis."""

    def __init__(
        self,
        surrogate: FunctionTrain[Array],
        train_samples: Array,
        train_values: Array,
        bkd: Backend[Array],
    ) -> None:
        if train_values.shape != (surrogate.nqoi(), train_samples.shape[1]):
            raise ValueError(
                "train_values must have shape (nqoi, nsamples) = "
                f"{(surrogate.nqoi(), train_samples.shape[1])}, got "
                f"{train_values.shape}"
            )
        self.surrogate = surrogate
        self.samples = train_samples
        self.values = train_values
        self.bkd = bkd
        self.nsamples = train_samples.shape[1]
        # The samples are fixed during training, so each basis matrix is
        # computed once for every evaluation.
        self.cache: BasisCache[Array] = cache_basis_matrices(
            surrogate.cores(), train_samples, bkd
        )

    def cores(self, params: Array) -> List[FunctionTrainCore[Array]]:
        """The train's cores at ``params`` (any shape with nparams entries)."""
        return self.surrogate.with_params(self.bkd.flatten(params)).cores()

    def value(self, residual: Array) -> Array:
        """``(1/2n) ||residual||^2``, shape (1, 1)."""
        mse = 0.5 * self.bkd.sum(residual**2) / self.nsamples
        return self.bkd.reshape(mse, (1, 1))

    def gradient(
        self,
        cores: List[FunctionTrainCore[Array]],
        lefts: List[Array],
        rights: List[Array],
        residual: Array,
    ) -> Array:
        """``J^T residual / n``, shape (nparams,), without forming J."""
        bkd = self.bkd
        cotangents = sweep_cotangents(lefts, rights, residual, bkd)
        return params_vjp(cores, self.samples, self.cache, cotangents, bkd) / (
            self.nsamples
        )


class FunctionTrainMSELoss(Generic[Array]):
    """Mean squared error loss for FunctionTrain fitting.

    L(params) = (1/2n) ||f_params(X) - Y||^2

    An ``ObjectiveProtocol`` with an analytic gradient. Each call evaluates
    the train afresh: nothing is kept between calls, so it is correct for
    any sequence of parameters and on any backend. An optimizer that asks
    for the value and the gradient at the same parameters should use
    :class:`FunctionTrainMSEObjective`, whose points share that work.

    Parameters
    ----------
    surrogate : FunctionTrain[Array]
        FunctionTrain surrogate to fit.
    train_samples : Array
        Training samples. Shape: (nvars, nsamples)
    train_values : Array
        Target values. Shape: (nqoi, nsamples)
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``train_values`` is not (nqoi, nsamples).
    """

    def __init__(
        self,
        surrogate: FunctionTrain[Array],
        train_samples: Array,
        train_values: Array,
        bkd: Backend[Array],
    ):
        self._data = _MSEData(surrogate, train_samples, train_values, bkd)
        self._bkd = bkd
        self._derivs: Derivatives[Array] = Derivatives.first_order(
            jacobian=self.jacobian
        )

    def derivatives(self) -> Derivatives[Array]:
        """Return the derivative bundle."""
        return self._derivs

    def bkd(self) -> Backend[Array]:
        """Return computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Number of parameters to optimize."""
        return self._data.surrogate.nparams()

    def nqoi(self) -> int:
        """Loss is scalar."""
        return 1

    def __call__(self, params: Array) -> Array:
        """Compute loss.

        Parameters
        ----------
        params : Array
            FunctionTrain parameters. Shape: (nvars, 1) or (nvars,)

        Returns
        -------
        Array
            Loss value. Shape: (1, 1)
        """
        data = self._data
        values = core_values(data.cores(params), data.samples, data.cache, self._bkd)
        pred = value_from_left_products(left_products(values, self._bkd))
        return data.value(pred - data.values)

    def jacobian(self, params: Array) -> Array:
        """Compute gradient of loss w.r.t. params.

        grad = (1/n) J^T (f(X) - Y), from one forward and one backward
        sweep; the parameter Jacobian J is not formed.

        Parameters
        ----------
        params : Array
            FunctionTrain parameters. Shape: (nvars, 1) or (nvars,)

        Returns
        -------
        Array
            Gradient. Shape: (1, nvars)
        """
        data, bkd = self._data, self._bkd
        cores = data.cores(params)
        values = core_values(cores, data.samples, data.cache, bkd)
        lefts, rights = left_products(values, bkd), right_products(values, bkd)
        residual = value_from_left_products(lefts) - data.values
        return bkd.reshape(data.gradient(cores, lefts, rights, residual), (1, -1))

    def __repr__(self) -> str:
        return (
            f"FunctionTrainMSELoss(nvars={self.nvars()}, "
            f"nsamples={self._data.nsamples}, nqoi={self._data.surrogate.nqoi()})"
        )


class FunctionTrainMSEPoint(Generic[Array]):
    """:class:`FunctionTrainMSEObjective` opened at one parameter vector.

    The cores are evaluated and the forward sweep is run once, when the
    value or the gradient is first asked for; the backward sweep runs only
    for the gradient. Everything is kept for this point only, so the
    point is always current.
    """

    def __init__(self, data: _MSEData[Array], x: Array, needs: Needs) -> None:
        self._data, self._x, self._needs = data, x, needs
        self._cores: Optional[List[FunctionTrainCore[Array]]] = None
        self._values: Optional[List[Array]] = None
        self._lefts: Optional[List[Array]] = None
        self._residual: Optional[Array] = None
        self._value: Optional[Array] = None
        self._gradient: Optional[Array] = None

    def _refuse_undeclared(self, declared: bool, what: str) -> None:
        if not declared:
            raise ValueError(
                f"{what} was not declared in this point's needs {self._needs}"
            )

    def _forward(
        self,
    ) -> "tuple[List[FunctionTrainCore[Array]], List[Array], List[Array], Array]":
        """The cores, their values, the forward sweep and the residual."""
        if (
            self._cores is None
            or self._values is None
            or self._lefts is None
            or self._residual is None
        ):
            data = self._data
            self._cores = data.cores(self._x)
            self._values = core_values(self._cores, data.samples, data.cache, data.bkd)
            self._lefts = left_products(self._values, data.bkd)
            self._residual = value_from_left_products(self._lefts) - data.values
        return self._cores, self._values, self._lefts, self._residual

    def x(self) -> Array:
        """The parameters. Shape: ``(nparams, 1)``."""
        return self._x

    def value(self) -> Array:
        """The loss. Shape: ``(1, 1)``."""
        self._refuse_undeclared(self._needs.value, "the value")
        if self._value is None:
            self._value = self._data.value(self._forward()[3])
        return self._value

    def gradient(self) -> Array:
        """The loss gradient. Shape: ``(nparams, 1)``."""
        self._refuse_undeclared(self._needs.gradient, "the gradient")
        if self._gradient is None:
            cores, values, lefts, residual = self._forward()
            rights = right_products(values, self._data.bkd)
            gradient = self._data.gradient(cores, lefts, rights, residual)
            self._gradient = self._data.bkd.reshape(gradient, (-1, 1))
        return self._gradient

    def hvp(self, vecs: Array) -> Array:
        """Not provided: the objective declares no Hessian products.

        Raises
        ------
        ValueError
            Always; ``capabilities().hvp`` is False.
        """
        raise ValueError(
            "FunctionTrainMSEObjective provides no Hessian-vector products"
        )

    def is_current(self) -> bool:
        """Always True: the point holds its own state."""
        return True


class FunctionTrainMSEObjective(Generic[Array]):
    """The FunctionTrain MSE loss as an objective an optimizer opens points of.

    L(params) = (1/2n) ||f_params(X) - Y||^2. The design space is
    parameter columns of shape (nparams, 1). A point evaluates the train
    once for its value and gradient (see :class:`FunctionTrainMSEPoint`).

    Parameters
    ----------
    surrogate : FunctionTrain[Array]
        FunctionTrain surrogate to fit; its structure, not its current
        parameters, defines the objective.
    train_samples : Array
        Training samples. Shape: (nvars, nsamples)
    train_values : Array
        Target values. Shape: (nqoi, nsamples)
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``train_values`` is not (nqoi, nsamples).
    """

    def __init__(
        self,
        surrogate: FunctionTrain[Array],
        train_samples: Array,
        train_values: Array,
        bkd: Backend[Array],
    ) -> None:
        self._data = _MSEData(surrogate, train_samples, train_values, bkd)
        self._space = BackendVectorSpace(
            SpaceDescriptor("parameters", surrogate.nparams(), backend_dtype_name(bkd)),
            bkd,
        )
        self._capabilities = PointCapabilities(gradient=True, hvp=False)

    def space(self) -> BackendVectorSpace[Array]:
        """The design space: columns of ``nparams`` entries."""
        return self._space

    def capabilities(self) -> PointCapabilities:
        """A gradient; no Hessian products."""
        return self._capabilities

    def at(self, x: Array, needs: Needs) -> FunctionTrainMSEPoint[Array]:
        """Open a point at a copy of ``x``, shape ``(nparams, 1)``.

        Raises
        ------
        ValueError
            If ``x`` has the wrong shape, or ``needs`` asks for more than
            :meth:`capabilities` covers.
        """
        validate_sample(self._data.surrogate.nparams(), x)
        if not self._capabilities.covers(needs):
            raise ValueError(
                f"needs {needs} exceed this objective's capabilities "
                f"{self._capabilities}"
            )
        return FunctionTrainMSEPoint(self._data, self._data.bkd.copy(x), needs)
