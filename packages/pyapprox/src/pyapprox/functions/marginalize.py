"""Dimension reduction for multivariate functions.

Provides tools for reducing the dimensionality of multivariate functions
via integration (marginalization) or cross-sections (fixing variables at
nominal values).  Works with any FunctionProtocol.

Two concrete reducers are provided:

* ``FunctionMarginalizer`` – integrates out variables with rules from a
  user-supplied provider (``SubsetRuleProviderProtocol``); each rule
  states the measure it integrates against.
* ``CrossSectionReducer`` – fixes non-kept variables at user-defined
  nominal values (no quadrature required).

Both satisfy ``DimensionReducerProtocol``, so higher-level tools such as
``PairPlotter`` can accept either interchangeably.
"""

# TODO: should this be moved to the interface.wrappers module

from __future__ import annotations

from typing import (
    Callable,
    Generic,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    runtime_checkable,
)

from pyapprox.functions.derivatives import (
    Derivatives,
    HVPFn,
    JacobianFn,
    WHVPFn,
)
from pyapprox.functions.protocols.function import FunctionProtocol
from pyapprox.functions.protocols.objective import (
    ObjectiveProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend

# TODO: This file is quite log. Consider spliting it up

M = TypeVar("M")
M_co = TypeVar("M_co", covariant=True)

# ------------------------------------------------------------------ #
# Protocols                                                          #
# ------------------------------------------------------------------ #


@runtime_checkable
class MeasuredIntegratorProtocol(Protocol, Generic[Array, M_co]):
    """Integrates a batched integrand against a measure it states.

    A fixed rule (``Cubature``, ``ChangeOfMeasure``, ``TensorProductRule``)
    evaluates the integrand once at its points; an adaptive integrator
    may refine until each row meets its tolerance. Either is passed in
    configured; the marginalizer does not distinguish them.
    """

    def measure(self) -> M_co:
        """Return the measure integrated against."""
        ...

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate ``func``, mapping (nvars, n) to (nrows, n); shape (nrows, 1)."""
        ...


@runtime_checkable
class SubsetRuleProviderProtocol(Protocol, Generic[Array, M_co]):
    """Provides a rule for integrating out any subset of the variables.

    The rule for ``integrate_indices`` integrates against a measure ν on
    those variables, which the rule reports through ``measure()``. For a
    product measure ν = ⊗ νᵢ,
    :class:`~pyapprox.quadrature.subset_rules.TensorProductSubsetRules`
    builds the rule from one 1-D rule per variable; for a single subset
    of any measure, :class:`FixedSubsetRules` returns one given rule.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def __call__(
        self, integrate_indices: Sequence[int]
    ) -> MeasuredIntegratorProtocol[Array, M_co]:
        """Return the integrator over the variables ``integrate_indices``.

        It evaluates integrands at points with one row per index, in the
        order given.
        """
        ...


class FixedSubsetRules(Generic[Array, M]):
    """A provider holding one rule for one subset of the variables.

    The rule may integrate against any measure on that subset, a
    dependent one included.

    Parameters
    ----------
    integrate_indices : Sequence[int]
        The variables the rule covers, in the order of its sample rows.
    rule : MeasuredIntegratorProtocol[Array, M]
        The rule.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    TypeError
        If ``rule`` does not satisfy ``MeasuredIntegratorProtocol``.
    """

    def __init__(
        self,
        integrate_indices: Sequence[int],
        rule: MeasuredIntegratorProtocol[Array, M],
        bkd: Backend[Array],
    ) -> None:
        if not isinstance(rule, MeasuredIntegratorProtocol):
            raise TypeError(
                "rule must satisfy MeasuredIntegratorProtocol, "
                f"got {type(rule).__name__}"
            )
        self._indices = list(integrate_indices)
        self._rule = rule
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def __call__(
        self, integrate_indices: Sequence[int]
    ) -> MeasuredIntegratorProtocol[Array, M]:
        """Return the rule if ``integrate_indices`` is its subset.

        Raises
        ------
        ValueError
            For any other subset.
        """
        if list(integrate_indices) != self._indices:
            raise ValueError(
                f"this provider covers variables {self._indices}, "
                f"got {list(integrate_indices)}"
            )
        return self._rule


def _stack_rows(rows: Mapping[int, Array], nvars: int, bkd: Backend[Array]) -> Array:
    """Stack ``rows[0], ..., rows[nvars - 1]`` along a new first axis."""
    return bkd.stack([rows[index] for index in range(nvars)], axis=0)


@runtime_checkable
class DimensionReducerProtocol(Protocol, Generic[Array]):
    """Reduces a d-dimensional function to a lower-dimensional one.

    Implementations include integration (marginalization) and
    cross-sections (fixing variables at nominal values).
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the number of variables in the original function."""
        ...

    def nqoi(self) -> int:
        """Return the number of quantities of interest."""
        ...

    def reduce(self, keep_indices: List[int]) -> "ReducedFunction[Array]":
        """Reduce to the specified variables.

        Parameters
        ----------
        keep_indices : List[int]
            Indices of variables to keep (0-based).

        Returns
        -------
        ReducedFunction[Array]
            A function satisfying FunctionProtocol with
            ``nvars = len(keep_indices)`` and the same ``nqoi``.
        """
        ...


# ------------------------------------------------------------------ #
# Reduced function wrapper                                           #
# ------------------------------------------------------------------ #


class ReducedFunction(Generic[Array]):
    """Function produced by dimension reduction.

    Satisfies FunctionProtocol: has ``bkd()``, ``nvars()``, ``nqoi()``,
    ``__call__()``.

    Parameters
    ----------
    nvars : int
        Number of remaining (kept) variables.
    nqoi : int
        Number of quantities of interest.
    eval_fn : Callable[[Array], Array]
        Function mapping ``(nvars, nsamples) -> (nqoi, nsamples)``.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        nvars: int,
        nqoi: int,
        eval_fn: Callable[[Array], Array],
        bkd: Backend[Array],
    ):
        self._nvars = nvars
        self._nqoi = nqoi
        self._eval_fn = eval_fn
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of input variables."""
        return self._nvars

    def nqoi(self) -> int:
        """Return the number of quantities of interest."""
        return self._nqoi

    def __call__(self, samples: Array) -> Array:
        """Evaluate the reduced function.

        Parameters
        ----------
        samples : Array
            Input samples of shape ``(nvars, nsamples)``.

        Returns
        -------
        Array
            Output values of shape ``(nqoi, nsamples)``.
        """
        return self._eval_fn(samples)


# Backward-compatible alias
MarginalizedFunction = ReducedFunction


# ------------------------------------------------------------------ #
# Concrete reducers                                                  #
# ------------------------------------------------------------------ #


class FunctionMarginalizer(Generic[Array, M]):
    """Integrates out variables from any function against a declared measure.

    ``marginalize(keep_indices)`` returns g(x_keep) = ∫ f(x_keep, x_int)
    dν(x_int), where ν is the measure of the rule the provider returns
    for the integrated variables (see :meth:`integrated_measure`). For a
    dependent ν this integrates against the marginal of the integrated
    block, not the conditional given x_keep.

    Satisfies ``DimensionReducerProtocol``.

    Parameters
    ----------
    function : FunctionProtocol[Array]
        A d-dimensional function; its backend is used.
    rule_provider : SubsetRuleProviderProtocol[Array, M]
        Returns a rule for any subset of variables to integrate out.

    Raises
    ------
    TypeError
        If ``rule_provider`` does not satisfy
        ``SubsetRuleProviderProtocol``.
    """

    def __init__(
        self,
        function: FunctionProtocol[Array],
        rule_provider: SubsetRuleProviderProtocol[Array, M],
    ) -> None:
        if not isinstance(rule_provider, SubsetRuleProviderProtocol):
            raise TypeError(
                "rule_provider must satisfy SubsetRuleProviderProtocol, "
                f"got {type(rule_provider).__name__}"
            )
        self._function = function
        self._rule_provider = rule_provider
        self._bkd = function.bkd()
        self._nvars = function.nvars()
        self._nqoi = function.nqoi()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables in the original function."""
        return self._nvars

    def nqoi(self) -> int:
        """Return the number of quantities of interest."""
        return self._nqoi

    def reduce(self, keep_indices: List[int]) -> ReducedFunction[Array]:
        """Integrate out all variables except *keep_indices*.

        Alias for :meth:`marginalize`.
        """
        return self.marginalize(keep_indices)

    def integrated_measure(self, keep_indices: List[int]) -> M:
        """Return the measure the variables outside *keep_indices* are
        integrated against.

        Raises
        ------
        ValueError
            If no variable is integrated out.
        """
        integrate_indices = sorted(set(range(self._nvars)) - set(keep_indices))
        if not integrate_indices:
            raise ValueError("keep_indices keeps every variable; nothing integrated")
        return self._rule_provider(integrate_indices).measure()

    def marginalize(self, keep_indices: List[int]) -> ReducedFunction[Array]:
        """Integrate out all variables except keep_indices.

        Parameters
        ----------
        keep_indices : List[int]
            Indices of variables to keep (0-based). The returned
            function has nvars = len(keep_indices).

        Returns
        -------
        ReducedFunction[Array]
            A function satisfying FunctionProtocol with
            nvars = len(keep_indices) and the same nqoi.
        """
        integrate_indices = sorted(set(range(self._nvars)) - set(keep_indices))

        if not integrate_indices:
            return ReducedFunction(
                self._nvars, self._nqoi, self._function.__call__, self._bkd
            )

        evaluator = _MarginalizedEvaluator(
            self._function,
            self._rule_provider(integrate_indices),
            list(keep_indices),
            integrate_indices,
        )
        return ReducedFunction(len(keep_indices), self._nqoi, evaluator, self._bkd)


class _BatchedIntegrand(Generic[Array]):
    """f(x_keep, ·) for a batch of kept points, one row per (qoi, point).

    Maps integration points (n_integrate, nquad) to values
    (nqoi * nsamples, nquad), ordered qoi-major. A module-level class,
    not a closure, so a reduced function pickles.
    """

    def __init__(
        self,
        function: FunctionProtocol[Array],
        samples_keep: Array,
        keep_indices: List[int],
        integrate_indices: List[int],
    ) -> None:
        self._function = function
        self._samples_keep = samples_keep
        self._keep_indices = keep_indices
        self._integrate_indices = integrate_indices

    def __call__(self, quad_samples: Array) -> Array:
        bkd = self._function.bkd()
        nsamples = self._samples_keep.shape[1]
        nquad = quad_samples.shape[1]
        # Repeat each keep-sample nquad times contiguously
        samples_rep = bkd.repeat(self._samples_keep, nquad, axis=1)
        # Tile quad points nsamples times
        quad_tiled = bkd.tile(quad_samples, (1, nsamples))
        # Assemble full d-dimensional sample array
        rows = {idx: samples_rep[kk] for kk, idx in enumerate(self._keep_indices)}
        rows.update(
            {idx: quad_tiled[kk] for kk, idx in enumerate(self._integrate_indices)}
        )
        # Evaluate function: (nqoi, nsamples * nquad)
        vals = self._function(_stack_rows(rows, self._function.nvars(), bkd))
        return bkd.reshape(vals, (self._function.nqoi() * nsamples, nquad))


class _MarginalizedEvaluator(Generic[Array, M]):
    """Evaluates g(x_keep) = ∫ f(x_keep, x_int) dν(x_int) with an integrator."""

    def __init__(
        self,
        function: FunctionProtocol[Array],
        integrator: MeasuredIntegratorProtocol[Array, M],
        keep_indices: List[int],
        integrate_indices: List[int],
    ) -> None:
        self._function = function
        self._integrator = integrator
        self._keep_indices = keep_indices
        self._integrate_indices = integrate_indices

    def __call__(self, samples_keep: Array) -> Array:
        """Return g at kept points (n_keep, nsamples); shape (nqoi, nsamples)."""
        integrand = _BatchedIntegrand(
            self._function, samples_keep, self._keep_indices, self._integrate_indices
        )
        # (nqoi * nsamples, 1) -> (nqoi, nsamples)
        return self._function.bkd().reshape(
            self._integrator.integrate(integrand),
            (self._function.nqoi(), samples_keep.shape[1]),
        )


class _CrossSectionEvaluator(Generic[Array]):
    """Evaluates f with the non-kept variables fixed at nominal values."""

    def __init__(
        self,
        function: FunctionProtocol[Array],
        nominal_values: Array,
        keep_indices: List[int],
        fix_indices: List[int],
    ) -> None:
        self._function = function
        self._nominal_values = nominal_values
        self._keep_indices = keep_indices
        self._fix_indices = fix_indices

    def __call__(self, samples_keep: Array) -> Array:
        """Return f at kept points (n_keep, nsamples); shape (nqoi, nsamples)."""
        bkd = self._function.bkd()
        ones = bkd.ones((samples_keep.shape[1],))
        rows = {idx: samples_keep[kk] for kk, idx in enumerate(self._keep_indices)}
        rows.update(
            {idx: self._nominal_values[idx] * ones for idx in self._fix_indices}
        )
        return self._function(_stack_rows(rows, self._function.nvars(), bkd))


class CrossSectionReducer(Generic[Array]):
    """Fixes non-kept variables at nominal values.

    Produces lower-dimensional ReducedFunction objects by substituting
    fixed nominal values for all variables not in *keep_indices*.

    Satisfies ``DimensionReducerProtocol``.

    Parameters
    ----------
    function : object
        A d-dimensional function satisfying FunctionProtocol.
    nominal_values : Array
        Shape ``(nvars,)`` giving the nominal value for each variable.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        function: FunctionProtocol[Array],
        nominal_values: Array,
        bkd: Backend[Array],
    ):
        self._function = function
        self._nominal_values = nominal_values
        self._bkd = bkd
        self._nvars = function.nvars()
        self._nqoi = function.nqoi()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables in the original function."""
        return self._nvars

    def nqoi(self) -> int:
        """Return the number of quantities of interest."""
        return self._nqoi

    def reduce(self, keep_indices: List[int]) -> ReducedFunction[Array]:
        """Fix all variables except *keep_indices* at nominal values.

        Parameters
        ----------
        keep_indices : List[int]
            Indices of variables to keep (0-based).

        Returns
        -------
        ReducedFunction[Array]
            A function satisfying FunctionProtocol with
            ``nvars = len(keep_indices)`` and the same ``nqoi``.
        """
        fix_indices = sorted(set(range(self._nvars)) - set(keep_indices))

        if not fix_indices:
            return ReducedFunction(
                self._nvars, self._nqoi, self._function.__call__, self._bkd
            )

        evaluator = _CrossSectionEvaluator(
            self._function, self._nominal_values, list(keep_indices), fix_indices
        )
        return ReducedFunction(len(keep_indices), self._nqoi, evaluator, self._bkd)


class ActiveSetFunction(Generic[Array]):
    """Fix a subset of variables at nominal values, expose only kept variables.

    Unlike CrossSectionReducer which returns ReducedFunction (evaluation only),
    ActiveSetFunction propagates jacobian/hvp/whvp from the wrapped
    model's ``Derivatives`` bundle, making it suitable for optimization.

    TODO: Consider consolidating with CrossSectionReducer by adding
    bundle propagation to ReducedFunction or the reducer itself.

    Parameters
    ----------
    function : object
        A function satisfying ObjectiveProtocol. Its derivative
        capability is read from its ``Derivatives`` bundle; a
        derivative-free function participates by returning
        ``Derivatives.none()``.
    nominal_values : Array
        Shape (nvars,). Nominal values for ALL variables.
    keep_indices : List[int]
        Indices of variables to keep (expose to the optimizer).
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        function: ObjectiveProtocol[Array],
        nominal_values: Array,
        keep_indices: List[int],
        bkd: Backend[Array],
    ) -> None:
        self._function = function
        self._nominal_values = nominal_values
        self._keep_indices = keep_indices
        self._bkd = bkd
        self._nvars_full: int = function.nvars()
        self._nqoi: int = function.nqoi()

        # Mirror the wrapped model's capability: each populated field is
        # wrapped in a restriction closure; absent capability stays
        # absent.
        if not isinstance(function, ObjectiveProtocol):
            raise TypeError(
                f"{type(function).__name__} must satisfy ObjectiveProtocol "
                "(a FunctionProtocol exposing derivatives()). If the "
                "function has no derivative capability, add a "
                "derivatives() method returning Derivatives.none()."
            )
        fd = function.derivatives()
        self._function_jac: Optional[JacobianFn[Array]] = fd.jacobian
        self._function_hvp: Optional[HVPFn[Array]] = fd.hvp
        self._function_whvp: Optional[WHVPFn[Array]] = fd.whvp
        self._derivs: Derivatives[Array] = Derivatives(
            jacobian=None if self._function_jac is None else self._jacobian,
            hvp=None if self._function_hvp is None else self._hvp,
            whvp=None if self._function_whvp is None else self._whvp,
        )

    def derivatives(self) -> Derivatives[Array]:
        """Return the restricted derivative bundle."""
        return self._derivs

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return len(self._keep_indices)

    def nqoi(self) -> int:
        return self._nqoi

    def _assemble(self, samples: Array) -> Array:
        """Assemble full-dimensional samples from kept variables.

        Parameters
        ----------
        samples : Array
            Shape (n_keep, nsamples).

        Returns
        -------
        Array
            Shape (nvars_full, nsamples).
        """
        bkd = self._bkd
        nsamples = samples.shape[1]
        ones = bkd.ones((nsamples,))
        rows = {
            idx: self._nominal_values[idx] * ones for idx in range(self._nvars_full)
        }
        rows.update({idx: samples[kk] for kk, idx in enumerate(self._keep_indices)})
        return _stack_rows(rows, self._nvars_full, bkd)

    def _expand_vec(self, vec: Array) -> Array:
        """Embed a kept-variable vector (n_keep, 1) as (nvars_full, 1), zero
        in the fixed variables."""
        zero = self._bkd.zeros_like(vec[0])
        rows = {idx: zero for idx in range(self._nvars_full)}
        rows.update({idx: vec[kk] for kk, idx in enumerate(self._keep_indices)})
        return _stack_rows(rows, self._nvars_full, self._bkd)

    def __call__(self, samples: Array) -> Array:
        """Evaluate the function at kept variables with fixed nominal values.

        Parameters
        ----------
        samples : Array
            Shape (n_keep, nsamples).

        Returns
        -------
        Array
            Shape (nqoi, nsamples).
        """
        full = self._assemble(samples)
        return self._function(full)

    def _jacobian(self, sample: Array) -> Array:
        """Jacobian w.r.t. kept variables only.

        Parameters
        ----------
        sample : Array
            Shape (n_keep, 1).

        Returns
        -------
        Array
            Shape (nqoi, n_keep).
        """
        function_jac = self._function_jac
        if function_jac is None:
            raise RuntimeError(
                "jacobian is unavailable; check derivatives() before calling"
            )
        full = self._assemble(sample)
        jac_full = function_jac(full)
        return jac_full[:, self._keep_indices]

    def _hvp(self, sample: Array, vec: Array) -> Array:
        """Hessian-vector product w.r.t. kept variables only.

        Parameters
        ----------
        sample : Array
            Shape (n_keep, 1).
        vec : Array
            Shape (n_keep, 1).

        Returns
        -------
        Array
            Shape (n_keep, 1).
        """
        function_hvp = self._function_hvp
        if function_hvp is None:
            raise RuntimeError("hvp is unavailable; check derivatives() before calling")
        full_sample = self._assemble(sample)
        result_full = function_hvp(full_sample, self._expand_vec(vec))
        return result_full[self._keep_indices, :]

    def _whvp(self, sample: Array, vec: Array, weights: Array) -> Array:
        """Weighted Hessian-vector product w.r.t. kept variables only.

        Parameters
        ----------
        sample : Array
            Shape (n_keep, 1).
        vec : Array
            Shape (n_keep, 1).
        weights : Array
            Shape (nqoi, 1).

        Returns
        -------
        Array
            Shape (n_keep, 1).
        """
        function_whvp = self._function_whvp
        if function_whvp is None:
            raise RuntimeError(
                "whvp is unavailable; check derivatives() before calling"
            )
        full_sample = self._assemble(sample)
        result_full = function_whvp(full_sample, self._expand_vec(vec), weights)
        return result_full[self._keep_indices, :]
