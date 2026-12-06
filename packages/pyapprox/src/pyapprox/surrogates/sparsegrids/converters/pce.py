"""Sparse grid to PCE converter.

This module provides converters to transform sparse grid interpolants into
Polynomial Chaos Expansions (PCE) using spectral projection.

The conversion works by:
1. Converting each tensor product subspace's Lagrange interpolant to PCE
2. Combining subspace PCEs using Smolyak coefficients

Important
---------
The ``orthonormal_bases_1d`` parameter must be created using
``create_bases_1d(marginals, bkd)`` from
``pyapprox.polynomials.univariate``. This returns
``TransformedBasis1D`` objects that handle domain transforms correctly,
ensuring quadrature points are in physical domain to match the sparse
grid's Lagrange nodes.

Do NOT pass raw ``OrthonormalPolynomial1D`` objects (e.g., ``LegendrePolynomial1D``)
directly, as their ``gauss_quadrature_rule()`` returns canonical domain points
which will cause incorrect spectral projection for non-canonical domains.
"""

from typing import Dict, Generic, List, Optional, Sequence, Tuple

from pyapprox.polynomials.univariate import LagrangeBasis1D
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import (
    PolynomialChaosExpansion,
)
from pyapprox.surrogates.affine.protocols import (
    PhysicalDomainBasis1DProtocol,
)
from pyapprox.surrogates.sparsegrids.combination_surrogate import (
    CombinationSurrogate,
)
from pyapprox.surrogates.sparsegrids.subspace import (
    TensorProductSubspace,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import cartesian_product_indices


def subspace_coefficients_by_index(
    indices: Array,
    coefficients: Array,
    nvars: int,
    bkd: Backend[Array],
) -> Dict[Tuple[int, ...], Array]:
    """Key one subspace's PCE coefficients by their multi-index.

    Subspaces carry different index sets, so combining them means
    merging by multi-index rather than adding coefficient arrays
    elementwise. This puts one subspace's conversion in the form that
    merge takes.

    The coefficients are copied. A caller that accumulates into the
    returned dict would otherwise alias the source array, so the first
    in-place addition would corrupt whatever else holds it, such as a
    per-subspace cache.

    Parameters
    ----------
    indices : Array
        Multi-indices, shape (nvars, nterms).
    coefficients : Array
        Coefficients, shape (nqoi, nterms).
    nvars : int
        Number of variables.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Dict[Tuple[int, ...], Array]
        Multi-index to (nqoi,) coefficients.
    """
    keyed: Dict[Tuple[int, ...], Array] = {}
    for term in range(indices.shape[1]):
        key = tuple(int(indices[dim, term]) for dim in range(nvars))
        keyed[key] = bkd.copy(coefficients[:, term])
    return keyed


def merge_coefficients_by_index(
    total: Dict[Tuple[int, ...], Array],
    addend: Dict[Tuple[int, ...], Array],
) -> None:
    """Add one keyed conversion into an accumulator, in place.

    Indices present in only one of the two are carried through
    unchanged, which is what makes this a merge rather than an
    elementwise add.

    Parameters
    ----------
    total : Dict[Tuple[int, ...], Array]
        Accumulator, modified in place. Must own its arrays; see
        ``subspace_coefficients_by_index``.
    addend : Dict[Tuple[int, ...], Array]
        Conversion to add, left unmodified.
    """
    for key, coefs in addend.items():
        if key in total:
            total[key] = total[key] + coefs
        else:
            total[key] = coefs


class TensorProductSubspaceToPCEConverter(Generic[Array]):
    """Convert a tensor product subspace to PCE coefficients.

    Uses spectral projection to convert Lagrange interpolant basis functions
    to orthonormal polynomial coefficients.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    orthonormal_bases_1d : Sequence[PhysicalDomainBasis1DProtocol[Array]]
        Univariate bases for each dimension, created via ``create_bases_1d()``.
        These define the target PCE basis and must return physical-domain
        quadrature points from ``gauss_quadrature_rule()``.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability import UniformMarginal
    >>> from pyapprox.surrogates.pairing.marginal_bases import create_bases_1d
    >>> bkd = NumpyBkd()
    >>> marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(2)]
    >>> bases_1d = create_bases_1d(marginals, bkd)
    >>> converter = TensorProductSubspaceToPCEConverter(bkd, bases_1d)

    See Also
    --------
    create_bases_1d : Factory function to create physical-domain bases.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        orthonormal_bases_1d: Sequence[PhysicalDomainBasis1DProtocol[Array]],
    ):
        self._bkd = bkd
        self._orthonormal_bases_1d = list(orthonormal_bases_1d)
        self._nvars = len(orthonormal_bases_1d)

        # Cache for computed projection coefficients
        # Key: (dim, tuple of node values), Value: projection coefficients array
        self._cached_projection_coefs: Dict[Tuple[int, Tuple[float, ...]], Array] = {}

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def _compute_univariate_projection_coefficients(
        self,
        dim: int,
        lagrange_nodes: Array,
    ) -> Array:
        """Compute coefficients to project 1D Lagrange basis to orthonormal poly.

        For each Lagrange basis function L_j(x) defined at nodes, compute
        the coefficients c_jk such that L_j(x) ≈ sum_k c_jk * P_k(x)
        where P_k are orthonormal polynomials.

        Parameters
        ----------
        dim : int
            Dimension index.
        lagrange_nodes : Array
            Nodes defining Lagrange basis, shape (npts,)

        Returns
        -------
        Array
            Projection coefficients, shape (npts, npts)
            Entry [j, k] is coefficient of P_k in expansion of L_j.
        """
        npts = lagrange_nodes.shape[0]

        # Get Gauss quadrature for spectral projection
        # Use enough points for exact integration of polynomial products
        ortho_basis = self._orthonormal_bases_1d[dim]
        ortho_basis.set_nterms(npts + 1)
        quad_pts, quad_wts = ortho_basis.gauss_quadrature_rule(npts + 1)

        # Evaluate orthonormal polynomials at quadrature points
        ortho_basis.set_nterms(npts)
        ortho_vals = ortho_basis(quad_pts)[:, :npts]  # (nquad, npts)

        # Evaluate Lagrange basis functions at quadrature points
        lagrange_vals = self._evaluate_lagrange_basis(
            lagrange_nodes, quad_pts[0, :]
        )  # (nquad, npts)

        # Compute projection coefficients via quadrature
        # c_jk = integral(L_j * P_k * weight) ≈ sum_i w_i * L_j(x_i) * P_k(x_i)
        # coefs[j, k] = sum_i w_i * lagrange_vals[i, j] * ortho_vals[i, k]
        weighted_ortho = ortho_vals * self._bkd.reshape(quad_wts, (-1, 1))
        coefs = self._bkd.dot(lagrange_vals.T, weighted_ortho)  # (npts, npts)

        return coefs

    def _evaluate_lagrange_basis(
        self,
        nodes: Array,
        x: Array,
    ) -> Array:
        """Evaluate all Lagrange basis functions at given points.

        Parameters
        ----------
        nodes : Array
            Interpolation nodes, shape (npts,)
        x : Array
            Evaluation points, shape (neval,)

        Returns
        -------
        Array
            Lagrange basis values, shape (neval, npts)
        """
        npts = nodes.shape[0]
        neval = x.shape[0]
        columns = []

        for j in range(npts):
            # L_j(x) = prod_{k != j} (x - x_k) / (x_j - x_k)
            x_j = self._bkd.to_float(nodes[j])
            L_j = self._bkd.ones((neval,))
            for k in range(npts):
                if k != j:
                    x_k = self._bkd.to_float(nodes[k])
                    L_j = L_j * (x - x_k) / (x_j - x_k)
            columns.append(L_j)

        return self._bkd.stack(columns, axis=1)

    def _get_projection_coefficients(
        self,
        dim: int,
        lagrange_nodes: Array,
    ) -> Array:
        """Get cached projection coefficients or compute them.

        Parameters
        ----------
        dim : int
            Dimension index.
        lagrange_nodes : Array
            Nodes defining Lagrange basis.

        Returns
        -------
        Array
            Projection coefficients.
        """
        # Create cache key from nodes (convert to tuple for hashing)
        flat = self._bkd.flatten(lagrange_nodes)
        nodes_key = tuple(self._bkd.to_float(n) for n in flat)
        cache_key = (dim, nodes_key)

        if cache_key not in self._cached_projection_coefs:
            flat_nodes = self._bkd.flatten(lagrange_nodes)
            self._cached_projection_coefs[cache_key] = (
                self._compute_univariate_projection_coefficients(dim, flat_nodes)
            )

        return self._cached_projection_coefs[cache_key]

    def _validate_bases(self, subspace: TensorProductSubspace[Array]) -> None:
        """Raise unless every dimension uses a polynomial basis.

        Spectral projection integrates each interpolation basis function
        against the orthonormal polynomials with Gauss quadrature. That
        is exact when the basis functions are themselves polynomials,
        and wrong otherwise: a piecewise basis has breakpoints the
        quadrature does not see, so the projection silently returns
        coefficients for a function that is not the interpolant.

        Checked here rather than documented, because the failure
        produces a plausible number instead of an exception.
        """
        for dim in range(self._nvars):
            basis = subspace.get_basis_1d(dim)
            if not isinstance(basis, LagrangeBasis1D):
                raise ValueError(
                    "conversion to a polynomial chaos expansion requires a "
                    "globally polynomial interpolation basis, but dimension "
                    f"{dim} uses {type(basis).__name__}. Gauss, Leja and "
                    "Clenshaw-Curtis qualify; piecewise bases do not. Use "
                    "QuadratureMoments, which needs only values and "
                    "quadrature weights."
                )

    def convert_subspace(
        self,
        subspace: TensorProductSubspace[Array],
    ) -> Tuple[Array, Array]:
        """Convert a tensor product subspace to PCE coefficients.

        Parameters
        ----------
        subspace : TensorProductSubspace[Array]
            Tensor product subspace with values set.

        Returns
        -------
        indices : Array
            Multi-indices for PCE terms, shape (nvars, nterms)
        coefficients : Array
            PCE coefficients, shape (nqoi, nterms)
        """
        values = subspace.get_values()
        if values is None:
            raise ValueError("Subspace values not set")

        self._validate_bases(subspace)

        nqoi = values.shape[0]

        # Get 1D projection coefficients for each dimension
        projection_coefs_1d: List[Array] = []
        npts_1d: List[int] = []

        for dim in range(self._nvars):
            samples_1d = subspace.get_samples_1d(dim)
            nodes = self._bkd.flatten(samples_1d)
            proj_coefs = self._get_projection_coefficients(dim, nodes)
            projection_coefs_1d.append(proj_coefs)
            npts_1d.append(nodes.shape[0])

        # The coefficients are p = (C_1 (x) ... (x) C_d)^T v, which is a
        # sequence of one-dimensional contractions rather than a sum over
        # every (term, sample) pair: reshape the values to a grid with one
        # axis per dimension and contract each axis with its own C_d. The
        # cost is O(N sum_d n_d) instead of O(N^2 d).
        tensor = self._bkd.reshape(values, [nqoi] + npts_1d)
        for dim in range(self._nvars):
            # Move this dimension's axis last, contract it with C_d, and
            # move the result back. C_d[j, i] is the coefficient of the
            # i-th orthonormal polynomial in the j-th Lagrange function,
            # so summing over j is what projects the values.
            tensor = self._bkd.moveaxis(tensor, dim + 1, -1)
            tensor = tensor @ projection_coefs_1d[dim]
            tensor = self._bkd.moveaxis(tensor, -1, dim + 1)

        nterms = 1
        for npts in npts_1d:
            nterms *= npts
        coefficients = self._bkd.reshape(tensor, (nqoi, nterms))

        # Same C-order (last dimension fastest) that
        # cartesian_product_samples gives the subspace's samples, so the
        # coefficients line up with these multi-indices.
        indices = cartesian_product_indices(npts_1d, self._bkd)

        return indices, coefficients


class SparseGridToPCEConverter(Generic[Array]):
    """Convert a CombinationSurrogate to a Polynomial Chaos Expansion.

    Uses spectral projection to convert each tensor product subspace's
    Lagrange interpolant to PCE, then combines using Smolyak coefficients.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    orthonormal_bases_1d : Sequence[PhysicalDomainBasis1DProtocol[Array]]
        Univariate bases for each dimension, created via ``create_bases_1d()``.
        These define the target PCE basis and must return physical-domain
        quadrature points from ``gauss_quadrature_rule()``.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability import UniformMarginal
    >>> from pyapprox.surrogates.pairing.marginal_bases import create_bases_1d
    >>> from pyapprox.surrogates.sparsegrids.isotropic_fitter import (
    ...     IsotropicSparseGridFitter,
    ... )
    >>> from pyapprox.surrogates.sparsegrids.basis_factory import (
    ...     GaussLagrangeFactory,
    ... )
    >>> from pyapprox.multiindex import LinearGrowthRule
    >>> bkd = NumpyBkd()
    >>> marginals = [UniformMarginal(0.0, 1.0, bkd) for _ in range(2)]
    >>> factories = [GaussLagrangeFactory(m, bkd) for m in marginals]
    >>> growth = LinearGrowthRule(scale=2, shift=1)
    >>> # ... build fitter, get samples, fit ...
    >>> bases_1d = create_bases_1d(marginals, bkd)
    >>> converter = SparseGridToPCEConverter(bkd, bases_1d)
    >>> # pce = converter.convert(result.surrogate)

    See Also
    --------
    create_bases_1d : Factory function to create physical-domain bases.
    TensorProductSubspaceToPCEConverter : Lower-level subspace converter.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        orthonormal_bases_1d: Sequence[PhysicalDomainBasis1DProtocol[Array]],
    ):
        self._bkd = bkd
        self._orthonormal_bases_1d = list(orthonormal_bases_1d)
        self._nvars = len(orthonormal_bases_1d)
        self._subspace_converter = TensorProductSubspaceToPCEConverter(
            bkd, self._orthonormal_bases_1d
        )

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def convert(
        self,
        surrogate: CombinationSurrogate[Array],
        nqoi: Optional[int] = None,
    ) -> PolynomialChaosExpansion[Array]:
        """Convert combination surrogate to Polynomial Chaos Expansion.

        Parameters
        ----------
        surrogate : CombinationSurrogate[Array]
            Fitted combination surrogate with subspace values set.
        nqoi : int, optional
            Number of quantities of interest. If None, inferred from
            surrogate.

        Returns
        -------
        PolynomialChaosExpansion[Array]
            The converted PCE.
        """
        if surrogate.nvars() != self._nvars:
            raise ValueError(
                f"Surrogate has {surrogate.nvars()} variables, "
                f"but converter has {self._nvars} bases"
            )

        subspaces = surrogate.subspaces()
        smolyak_coefs = surrogate.coefficients()

        if len(subspaces) == 0:
            raise ValueError("Sparse grid has no subspaces")

        # Determine nqoi from first subspace
        first_values = subspaces[0].get_values()
        if first_values is None:
            raise ValueError("Sparse grid values not set")
        if nqoi is None:
            nqoi = first_values.shape[0]  # nqoi is first dimension

        # Collect all unique indices and their coefficients
        # Key: multi-index tuple, Value: coefficient array
        all_indices: Dict[Tuple[int, ...], Array] = {}

        for subspace_idx, subspace in enumerate(subspaces):
            # Smolyak coefficients are sums of +-1, so they are exactly
            # integral and a zero is exact rather than the residue of
            # cancellation. Such a subspace contributes nothing, and
            # skipping it avoids a whole conversion; 13-42% of
            # subspaces are zero in practice.
            coef = smolyak_coefs[subspace_idx]
            # to_float only to decide whether to skip; coef itself stays
            # an array below so the expansion remains differentiable.
            if self._bkd.to_float(coef) == 0.0:
                continue

            indices, coefficients = self._subspace_converter.convert_subspace(subspace)

            # Combine with Smolyak coefficient
            weighted_coefficients = coef * coefficients

            # Subspaces carry different index sets, so this merges by
            # multi-index rather than adding coefficients elementwise.
            merge_coefficients_by_index(
                all_indices,
                subspace_coefficients_by_index(
                    indices, weighted_coefficients, self._nvars, self._bkd
                ),
            )

        # Build final PCE
        nterms = len(all_indices)
        if nterms == 0:
            pce_indices = self._bkd.zeros(
                (self._nvars, 0), dtype=self._bkd.index_dtype()
            )
            pce_coefficients = self._bkd.zeros((nqoi, 0))
        else:
            pce_indices = self._bkd.asarray(
                [
                    [idx_tuple[dim] for idx_tuple in all_indices]
                    for dim in range(self._nvars)
                ],
                dtype=self._bkd.index_dtype(),
            )
            pce_coefficients = self._bkd.stack(list(all_indices.values()), axis=1)

        # Determine maximum index in each dimension and set 1D basis nterms
        max_indices = [0] * self._nvars
        for idx_tuple in all_indices.keys():
            for dim in range(self._nvars):
                max_indices[dim] = max(max_indices[dim], idx_tuple[dim])

        for dim in range(self._nvars):
            # Need nterms >= max_index + 1 for evaluation
            required_nterms = max_indices[dim] + 1
            if self._orthonormal_bases_1d[dim].nterms() < required_nterms:
                self._orthonormal_bases_1d[dim].set_nterms(required_nterms)

        # Create PCE with these indices
        basis = OrthonormalPolynomialBasis(
            self._orthonormal_bases_1d, self._bkd, pce_indices
        )
        pce = PolynomialChaosExpansion(basis, self._bkd, nqoi)
        # PCE expects coefficients in (nterms, nqoi) format
        pce.set_coefficients(pce_coefficients.T)

        return pce
