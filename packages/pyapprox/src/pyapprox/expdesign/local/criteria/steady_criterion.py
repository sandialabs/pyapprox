r"""Local OED criteria as functions of a steady design state.

The A-, C-, I-, G- and R-optimal criteria are quadratic forms of the
columns of :math:`X = M_1(w)^{-1} C` for a fixed right-hand side
:math:`C`:

.. math::

    q_j(w) = x_j^\top M_0(w)\, x_j, \qquad M_1(w)\, X = C,

summed over the columns for a scalar criterion, or one entry per column
for a vector criterion. :class:`SteadyDesignCriterion` is that map,
built on the steady implicit-function engine: the state equation
:class:`~pyapprox.expdesign.local.design_residual.DesignResidual`, the
term :class:`~pyapprox.expdesign.local.column_quadratic_forms.
ColumnQuadraticForms` (through :class:`~pyapprox.implicitfunction.
mapped_terms.Summed` for a scalar criterion), both reading one
:class:`~pyapprox.expdesign.local.design_residual.DesignWeights`, solved
by a :class:`~pyapprox.implicitfunction.steady_function.
SteadyImplicitMap` whose block-diagonal Jacobian
:math:`I_m \otimes M_1(w)` is factored once per weights
(:class:`~pyapprox.implicitfunction.setups.KeepStateFree`). Gradients
come from one adjoint solve per entry, and Hessian-vector products from
the second-order adjoint, all with that factorization.

Nothing is kept between calls: every evaluation sets the weights and
solves again, so a value at one weight vector never answers for another.
"""

from typing import Generic, Optional

from pyapprox.expdesign.local.column_quadratic_forms import ColumnQuadraticForms
from pyapprox.expdesign.local.design_residual import DesignResidual, DesignWeights
from pyapprox.expdesign.local.protocols.design_matrices import (
    DesignMatricesProtocol,
)
from pyapprox.implicitfunction.functional_terms import StateTermProtocol
from pyapprox.implicitfunction.implicit_map import (
    ArrayParameters,
    ImplicitMapFunction,
)
from pyapprox.implicitfunction.mapped_terms import MappedStateTerm, Summed
from pyapprox.implicitfunction.setups import KeepStateFree
from pyapprox.implicitfunction.state_functional import StateFunctional
from pyapprox.implicitfunction.steady_function import (
    SteadyImplicitMap,
    SteadyImplicitPoint,
)
from pyapprox.linalg.backend_block_diagonal import (
    BlockDiagonalFormat,
    BlockDiagonalLU,
)
from pyapprox.linalg.operators import LinearSolverProtocol
from pyapprox.linalg.rootfinding.nonlinear import Newton
from pyapprox.util.backends.protocols import Array, Backend

DesignPoint = SteadyImplicitPoint[Array, BlockDiagonalFormat[Array]]


def require_design_matrices(
    design_matrices: DesignMatricesProtocol[Array],
) -> DesignMatricesProtocol[Array]:
    """``design_matrices``, refused unless it satisfies
    ``DesignMatricesProtocol``: what a criterion checks before reading it.

    Raises
    ------
    TypeError
        If it does not.
    """
    if not isinstance(design_matrices, DesignMatricesProtocol):
        raise TypeError(
            "design_matrices must satisfy DesignMatricesProtocol, got "
            f"{type(design_matrices).__name__}"
        )
    return design_matrices


class SteadyDesignCriterion(ImplicitMapFunction[DesignPoint[Array], Array, Array]):
    r"""The quadratic forms :math:`x_j^\top M_0(w)\, x_j` of the columns of
    :math:`X = M_1(w)^{-1} C`, as a function of the design weights.

    Satisfies ``FunctionProtocol`` and ``LocalOEDCriterionProtocol``.
    Samples are weight columns ``(nvars, nsamples)``; the Jacobian is
    formed by adjoint rows when there are no more entries than weights,
    else by tangent columns. ``derivatives()`` carries the Jacobian and the
    weighted Hessian-vector product, and the plain one for a scalar
    criterion.

    The solve and its derivatives are differentiable on an autodiff
    backend: the weights reach the factorization through backend
    operations only.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol
        Supplies the per-point matrices :math:`M_{0,k}` and
        :math:`M_{1,k}`.
    rhs : Array
        :math:`C`. Shape: ``(ndesign_vars, m)``
    bkd : Backend
        The backend of the weights and values.
    summed : bool
        Whether the value is the sum of the ``m`` forms (one entry) or the
        forms themselves (``m`` entries).
    solver : LinearSolverProtocol, optional
        Factors the block-diagonal Jacobian. Default: ``BlockDiagonalLU``.

    Raises
    ------
    TypeError
        If ``design_matrices`` does not satisfy ``DesignMatricesProtocol``.
    ValueError
        If ``rhs`` does not have ``ndesign_vars`` rows.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        rhs: Array,
        bkd: Backend[Array],
        summed: bool,
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        self._design_matrices = require_design_matrices(design_matrices)
        weights: DesignWeights[Array] = DesignWeights(
            bkd, design_matrices.ndesign_pts()
        )
        residual: DesignResidual[Array] = DesignResidual(
            weights, design_matrices.M1k(), rhs
        )
        nrhs = residual.nrhs()
        forms: ColumnQuadraticForms[Array] = ColumnQuadraticForms(
            weights, design_matrices.M0k(), nrhs
        )
        term: StateTermProtocol[Array, Array] = (
            MappedStateTerm(forms, Summed(bkd, nrhs)) if summed else forms
        )
        nqoi = 1 if summed else nrhs
        functional: StateFunctional[Array, Array] = StateFunctional.from_terms(
            bkd, nqoi, state_terms=(term,)
        )
        # R is affine in the state: Newton takes the one exact step.
        newton: Newton[Array, Array] = Newton(maxiters=1)
        self._map: SteadyImplicitMap[Array, BlockDiagonalFormat[Array]] = (
            SteadyImplicitMap(
                residual,
                residual.space(),
                weights,
                KeepStateFree(BlockDiagonalLU(bkd) if solver is None else solver),
                newton,
                functional,
                residual.space().zeros(1),
            )
        )
        super().__init__(self._map, ArrayParameters(bkd))

    def __call__(self, design_weights: Array) -> Array:
        """The value at each weight column, one solve per column.

        Parameters
        ----------
        design_weights : Array
            Shape: ``(nvars, nsamples)``

        Returns
        -------
        Array
            Shape: ``(nqoi, nsamples)``
        """
        return super().__call__(design_weights)

    def implicit_map(self) -> SteadyImplicitMap[Array, BlockDiagonalFormat[Array]]:
        """The steady map of weight columns, whose points give the
        derivatives at one solve."""
        return self._map

    def ndesign_vars(self) -> int:
        """The number of basis functions."""
        return self._design_matrices.ndesign_vars()

    def is_homoscedastic(self) -> bool:
        """Whether the noise is the same at every design point."""
        return self._design_matrices.is_homoscedastic()

    def design_matrices(self) -> DesignMatricesProtocol[Array]:
        """The design matrices."""
        return self._design_matrices

    def jacobian(self, design_weights: Array) -> Array:
        """The Jacobian in the weights, one solve and one adjoint (or
        tangent) solve per entry (or weight).

        Parameters
        ----------
        design_weights : Array
            Shape: ``(nvars, 1)``

        Returns
        -------
        Array
            Shape: ``(nqoi, nvars)``
        """
        return self._jacobian(design_weights)


class ScalarSteadyDesignCriterion(SteadyDesignCriterion[Array], Generic[Array]):
    """A :class:`SteadyDesignCriterion` whose value is the sum of its
    forms: one entry, with a Hessian-vector product."""

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        rhs: Array,
        bkd: Backend[Array],
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        super().__init__(design_matrices, rhs, bkd, True, solver)

    def hvp(self, design_weights: Array, vec: Array) -> Array:
        """The Hessian-vector product in the weights: one solve, an
        adjoint, a tangent and a second adjoint solve.

        Parameters
        ----------
        design_weights : Array
            Shape: ``(nvars, 1)``
        vec : Array
            Direction. Shape: ``(nvars, 1)``

        Returns
        -------
        Array
            Shape: ``(nvars, 1)``
        """
        return self._hvp(design_weights, vec)
