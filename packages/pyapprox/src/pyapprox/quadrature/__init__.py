"""Quadrature rules for numerical integration.

This module provides quadrature rules for numerical integration including:
- Tensor product quadrature rules
- Stroud cubature rules for hypercubes

Rules take 1-D rules and never a marginal distribution; Gauss rules for
a marginal are built by
:func:`pyapprox.surrogates.affine.marginal_quadrature.gauss_rule_for_marginal`.

Key classes:
- CommonMeasureTensorRule: Tensor of 1-D reference rules on one measure,
  declaring its d-variate version
- MixedMeasureTensorRule: Tensor of 1-D reference rules on any measures,
  declaring their ProductReference
- TensorProductQuadratureRule: Tensor product of 1D rules
- ParameterizedTensorProductQuadratureRule: Level-parameterized tensor product
- StroudCdD2, StroudCdD3, StroudCdD5: Stroud cubature rules

Protocols:
- UnivariateQuadratureRuleProtocol: 1D quadrature
- MultivariateQuadratureRuleProtocol: Fixed multivariate quadrature
- ParameterizedQuadratureRuleProtocol: Level-parameterized quadrature
- AdaptiveQuadratureRuleProtocol: Adaptive quadrature
"""

from .cubature import (
    StroudCdD2,
    StroudCdD3,
    StroudCdD5,
)
from .measures import ProductReference
from .tensor_product import (
    ParameterizedTensorProductQuadratureRule,
    TensorProductQuadratureRule,
)
from .tensor_reference import CommonMeasureTensorRule, MixedMeasureTensorRule

__all__ = [
    # Tensor product
    "TensorProductQuadratureRule",
    "ParameterizedTensorProductQuadratureRule",
    # Tensor reference rules and their measures
    "CommonMeasureTensorRule",
    "MixedMeasureTensorRule",
    "ProductReference",
    # Cubature
    "StroudCdD2",
    "StroudCdD3",
    "StroudCdD5",
]
