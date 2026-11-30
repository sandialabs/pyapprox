"""
Multi-output kernels for modeling covariance across multiple outputs.

This module provides kernel implementations for multi-output Gaussian processes
and other multi-output surrogate models.

Key Protocols
-------------
- MultiOutputKernelProtocol: Protocol for multi-output kernel implementations
- ScalingFunctionProtocol: Protocol for spatially varying scaling functions

Kernel Implementations
---------------------
- IndependentMultiOutputKernel: Independent kernels per output (block-diagonal)
- LinearCoregionalizationKernel: Linear model of coregionalization (LMC)
- MultiLevelKernel: Sequential autoregressive multi-level kernel
  (``pyapprox.kernels.multioutput.multilevel``)
- DAGMultiOutputKernel: General DAG-based autoregressive kernel
  (``pyapprox.kernels.multioutput.dag_kernel``)

The two autoregressive kernels use networkx, so they are imported from
their own modules; importing this package does not load networkx.

Supporting Classes
------------------
- PolynomialScalingFunction: Polynomial scaling ρ(x) = c0 + c1*x1 + ...
- PolynomialScalingKernel: Kernel from polynomial scaling K(x,x') = ρ(x)*ρ(x')
- CovarianceHyperParameter: Learnable covariance matrices via hyperspherical
parameterization

Examples
--------
Basic multi-output kernel:

>>> from pyapprox.kernels import MaternKernel
>>> from pyapprox.kernels.multioutput import IndependentMultiOutputKernel
>>> from pyapprox.util.backends.numpy import NumpyBkd
>>> import numpy as np
>>> bkd = NumpyBkd()
>>> # Create independent kernels for 2 outputs
>>> kernel1 = MaternKernel(2.5, [1.0, 1.0], (0.1, 10.0), 2, bkd)
>>> kernel2 = MaternKernel(1.5, [0.5, 0.5], (0.1, 10.0), 2, bkd)
>>> mo_kernel = IndependentMultiOutputKernel([kernel1, kernel2])

DAG-based autoregressive kernel:

>>> import networkx as nx
>>> from pyapprox.kernels import PolynomialScalingFunction
>>> from pyapprox.kernels.multioutput.dag_kernel import DAGMultiOutputKernel
>>> # Define structure: 0 -> 1 -> 2 <- 3 (diamond)
>>> dag = nx.DiGraph()
>>> dag.add_nodes_from([0, 1, 2, 3])
>>> dag.add_edges_from([(0, 1), (1, 2), (3, 2)])
>>> # Create kernels and scalings...
>>> kernel = DAGMultiOutputKernel(dag, discrepancy_kernels, edge_scalings)
"""

from ..scalings import (
    PolynomialScalingFunction,
    PolynomialScalingKernel,
    ScalingFunctionProtocol,
)
from .covariance_hyperparameter import CovarianceHyperParameter
from .independent import IndependentMultiOutputKernel
from .linear_coregionalization import LinearCoregionalizationKernel
from .protocols import MultiOutputKernelProtocol

__all__ = [
    # Protocols
    "MultiOutputKernelProtocol",
    "ScalingFunctionProtocol",
    # Kernel implementations
    "IndependentMultiOutputKernel",
    "LinearCoregionalizationKernel",
    # Supporting classes
    "PolynomialScalingFunction",
    "PolynomialScalingKernel",
    "CovarianceHyperParameter",
]
