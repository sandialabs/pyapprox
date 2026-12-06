"""Quadrature rules for numerical integration.

This module provides quadrature rules for numerical integration including:
- Tensor product quadrature rules
- Stroud cubature rules for hypercubes
- Clenshaw-Curtis quadrature on [-1, 1]

Rules take 1-D rules and never a marginal distribution; Gauss rules for
a marginal are built by
:func:`pyapprox.surrogates.pairing.marginal_quadrature.gauss_rule_for_marginal`.

Key classes:
- TensorProductRule: Tensor product of 1-D (points, weights) rules
- ParameterizedTensorProductQuadratureRule: Level-parameterized tensor product
- StroudCdD2, StroudCdD3, StroudCdD5: Stroud cubature rules

Protocols:
- UnivariateQuadratureRuleProtocol: 1D quadrature
- MultivariateQuadratureRuleProtocol: Fixed multivariate quadrature
- ParameterizedQuadratureRuleProtocol: Level-parameterized quadrature
- AdaptiveQuadratureRuleProtocol: Adaptive quadrature
"""

from .clenshaw_curtis import ClenshawCurtisQuadratureRule
from .cubature import (
    StroudCdD2,
    StroudCdD3,
    StroudCdD5,
)
from .subset_rules import TensorProductRule
from .tensor_product import ParameterizedTensorProductQuadratureRule

__all__ = [
    # Tensor product
    "ParameterizedTensorProductQuadratureRule",
    "TensorProductRule",
    # Closed-form rules
    "ClenshawCurtisQuadratureRule",
    "StroudCdD2",
    "StroudCdD3",
    "StroudCdD5",
]
