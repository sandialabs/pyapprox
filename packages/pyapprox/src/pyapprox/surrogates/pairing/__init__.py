"""Pair marginal distributions with their polynomials, maps and rules.

The glue that takes a joint or its marginals and derives from them the
orthonormal polynomial, the map onto its domain and the Gauss rule of each
variable (:mod:`.marginal_bases`, :mod:`.marginal_quadrature`). It is the
lowest home for code that needs both ``probability`` and the approximation
packages. Method subpackages of ``surrogates`` do not import it: they take
the bases, maps and rules it builds.
"""
