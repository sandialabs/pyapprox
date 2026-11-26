"""Library-neutral protocols for vectors, operators and solvers.

Nothing in this package imports a particular linear-algebra or
discretization library; stacks implementing these protocols live
beside it, in :mod:`pyapprox.linalg`.
"""

from pyapprox.linalg.operators.algebra import (
    BlockAssembled,
    Product,
    RowPartitionProtocol,
    ScaledSum,
    Transposed,
    as_matrix_free,
    block_properties,
    product_properties,
    scaled_sum_properties,
)
from pyapprox.linalg.operators.blocks import (
    BlockInnerProductSpace,
    BlockLowerTriangularHandle,
    BlockOperator,
    BlockVector,
    BlockVectorSpace,
)
from pyapprox.linalg.operators.constraints import (
    RowReplacedOperator,
    RowsZeroedOperator,
    SymmetricEliminatedOperator,
    rows_replaced_properties,
    rows_zeroed_properties,
    symmetric_eliminated_properties,
)
from pyapprox.linalg.operators.descriptor import (
    SpaceDescriptor,
    SpaceMismatchError,
)
from pyapprox.linalg.operators.formats import FormatProtocol, MatrixFree
from pyapprox.linalg.operators.identity import IdentityOperator
from pyapprox.linalg.operators.krylov import GMRES, ConjugateGradient
from pyapprox.linalg.operators.linearization import (
    JacobianSnapshotProtocol,
    LinearizationPoint,
    LinearizedOperator,
)
from pyapprox.linalg.operators.protocols import (
    ActionOperatorProtocol,
    DiagonalCapableProtocol,
    InnerProductSpaceProtocol,
    LinearMapProtocol,
    OperatorProperties,
    RowSetProtocol,
    VectorSpaceProtocol,
)
from pyapprox.linalg.operators.solvers import (
    DiagonalSolver,
    LinearSolverProtocol,
    SolveFailedError,
    SolveInfo,
    SolverHandleBase,
    SolverHandleProtocol,
)
from pyapprox.linalg.operators.zero import ZeroOperator

__all__ = [
    "ActionOperatorProtocol",
    "BlockAssembled",
    "BlockInnerProductSpace",
    "BlockLowerTriangularHandle",
    "BlockOperator",
    "BlockVector",
    "BlockVectorSpace",
    "ConjugateGradient",
    "GMRES",
    "DiagonalCapableProtocol",
    "DiagonalSolver",
    "FormatProtocol",
    "IdentityOperator",
    "JacobianSnapshotProtocol",
    "LinearizationPoint",
    "LinearizedOperator",
    "SpaceDescriptor",
    "SpaceMismatchError",
    "LinearMapProtocol",
    "LinearSolverProtocol",
    "MatrixFree",
    "OperatorProperties",
    "Product",
    "RowPartitionProtocol",
    "RowReplacedOperator",
    "RowSetProtocol",
    "RowsZeroedOperator",
    "ScaledSum",
    "SolveFailedError",
    "SolveInfo",
    "SolverHandleBase",
    "SolverHandleProtocol",
    "SymmetricEliminatedOperator",
    "Transposed",
    "VectorSpaceProtocol",
    "ZeroOperator",
    "InnerProductSpaceProtocol",
    "as_matrix_free",
    "block_properties",
    "product_properties",
    "rows_replaced_properties",
    "rows_zeroed_properties",
    "scaled_sum_properties",
    "symmetric_eliminated_properties",
]
