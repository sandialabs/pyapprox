"""Orthonormal polynomial 1D basis functions defined by a recurrence.

Orthonormal polynomial families differ only in how their three-term
recursion coefficients are computed. That computation is an object
satisfying :class:`RecurrenceProtocol`, injected into the one concrete
:class:`OrthonormalPolynomial1D`, which stores, evaluates and
differentiates the polynomials and builds their Gauss rules.
"""

from typing import Callable, Generic, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class RecurrenceProtocol(Protocol, Generic[Array]):
    """Computes the three-term recursion coefficients of a family.

    Row ``n`` holds ``(a_n, b_n)`` of the orthonormal recurrence
    ``b_{n+1} p_{n+1}(x) = (x - a_n) p_n(x) - b_n p_{n-1}(x)`` with
    ``p_0 = 1 / b_0``.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows of recursion coefficients.

        Parameters
        ----------
        ab : Array or None
            Rows already computed, shape ``(nstart, 2)``, or None to
            compute from row 0.
        nterms : int
            Number of rows to return.

        Returns
        -------
        Array
            Shape ``(nterms, 2)``. The first ``nstart`` rows are ``ab``
            when ``nterms > nstart``.
        """
        ...


def extend_recurrence_rows(
    ab: Optional[Array],
    nterms: int,
    rows: Callable[[int, int], Array],
    bkd: Backend[Array],
) -> Array:
    """Append the rows ``ab`` lacks, computing only those.

    Parameters
    ----------
    ab : Array or None
        Rows already computed, shape ``(nstart, 2)``, or None.
    nterms : int
        Number of rows to return.
    rows : Callable[[int, int], Array]
        ``rows(start, nterms)`` returns rows ``start`` to ``nterms - 1``,
        shape ``(nterms - start, 2)``.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Shape ``(nterms, 2)``; ``ab[:nterms]`` when ``ab`` already holds
        ``nterms`` rows.
    """
    start = 0 if ab is None else ab.shape[0]
    if ab is None:
        if nterms <= 0:
            return bkd.zeros((0, 2))
        return rows(0, nterms)
    if nterms <= start:
        return ab[:nterms]
    return bkd.concatenate([ab, rows(start, nterms)], axis=0)


def evaluate_orthonormal_polynomial_1d(
    rcoefs: Array, bkd: Backend[Array], samples: Array
) -> Array:
    """Evaluate orthonormal polynomial using recursion coefficients.

    Parameters
    ----------
    rcoefs : Array
        Recursion coefficients. Shape: (nterms, 2)
        Column 0: alpha coefficients
        Column 1: beta coefficients
    bkd : Backend[Array]
        Computational backend.
    samples : Array
        Sample points. Shape: (1, nsamples)

    Returns
    -------
    Array
        Polynomial values. Shape: (nsamples, nterms)
    """
    # samples passed in is 2D array with shape [1, nsamples], squeeze to 1D
    samples_1d = samples[0]
    nsamples = samples_1d.shape[0]
    nterms = rcoefs.shape[0]

    vals = [1.0 / rcoefs[0, 1] * bkd.ones((nsamples,))]

    if nterms > 1:
        vals.append(1 / rcoefs[1, 1] * ((samples_1d - rcoefs[0, 0]) * vals[0]))

    for jj in range(2, nterms):
        vals.append(
            1.0
            / rcoefs[jj, 1]
            * (
                (samples_1d - rcoefs[jj - 1, 0]) * vals[jj - 1]
                - rcoefs[jj - 1, 1] * vals[jj - 2]
            )
        )
    return bkd.stack(vals, axis=1)


def evaluate_orthonormal_polynomial_derivatives_1d(
    rcoefs: Array,
    bkd: Backend[Array],
    samples: Array,
    order: int,
    return_all: bool = False,
) -> Array:
    """Evaluate derivatives of orthonormal polynomial.

    Parameters
    ----------
    rcoefs : Array
        Recursion coefficients. Shape: (nterms, 2)
    bkd : Backend[Array]
        Computational backend.
    samples : Array
        Sample points. Shape: (1, nsamples)
    order : int
        Derivative order. 0 = values, 1 = first derivative, etc.
    return_all : bool, optional
        If True, return all derivatives up to order. Default False.

    Returns
    -------
    Array
        If return_all: Shape (nsamples, nterms * (order+1))
        Otherwise: Shape (nsamples, nterms)
    """
    if order < 0:
        raise ValueError(f"derivative order {order} must be >= 0")

    vals = evaluate_orthonormal_polynomial_1d(rcoefs, bkd, samples)

    # samples passed in is 2D array with shape [1, nsamples], squeeze to 1D
    samples_1d = samples[0]
    nsamples = samples_1d.shape[0]

    nterms = rcoefs.shape[0]
    a = rcoefs[:, 0]
    b = rcoefs[:, 1]

    result = [vals]
    vals_T = vals.T

    for _order in range(1, order + 1):
        can_derivs = []
        for jj in range(_order):
            can_derivs.append(bkd.full((nsamples,), 0.0))

        # Use log-gamma to avoid overflow issues
        can_derivs.append(
            bkd.exp(
                bkd.gammaln(bkd.asarray(_order + 1, dtype=bkd.real_dtype()))
                - 0.5 * bkd.sum(bkd.log(b[: _order + 1] ** 2))
            )
            * bkd.ones((nsamples,))
        )

        for jj in range(_order + 1, nterms):
            can_derivs.append(
                (
                    (samples_1d - a[jj - 1]) * can_derivs[jj - 1]
                    - b[jj - 1] * can_derivs[jj - 2]
                    + _order * vals_T[jj - 1]
                )
                / b[jj]
            )

        derivs = bkd.stack(can_derivs, axis=1)
        vals_T = derivs.T
        result.append(derivs)

    if return_all:
        return bkd.hstack(result)
    return result[-1]


class OrthonormalPolynomial1D(Generic[Array]):
    """Orthonormal polynomials defined by an injected recurrence.

    The polynomial keeps the recursion coefficients in a store that only
    grows: :meth:`set_nterms` asks the recurrence for new rows only when
    ``nterms`` exceeds the store, and otherwise changes which leading
    rows are in use. Every reader sees those ``nterms`` rows.

    This class operates in the canonical domain of the polynomial.
    Transformations to/from physical domain are handled separately.

    Subclasses set the class attribute `_operates_in_physical_domain`
    to True if they operate directly in the physical domain (e.g., discrete
    polynomials on actual support points). By default, polynomials operate
    in canonical domain and require a transform wrapper for physical domain
    samples.

    Parameters
    ----------
    recurrence : RecurrenceProtocol[Array]
        Computes the recursion coefficients. Its backend is the
        polynomial's.

    Attributes
    ----------
    _operates_in_physical_domain : bool
        Class attribute. If True, polynomial expects physical domain samples.
        If False (default), polynomial expects canonical domain samples.
    """

    # Class attribute: override in subclasses that operate in physical domain
    _operates_in_physical_domain: bool = False

    def __init__(self, recurrence: RecurrenceProtocol[Array]) -> None:
        if not isinstance(recurrence, RecurrenceProtocol):
            raise TypeError(
                "recurrence must satisfy RecurrenceProtocol (bkd, extend), "
                f"got {type(recurrence).__name__}"
            )
        self._recurrence = recurrence
        self._bkd = recurrence.bkd()
        self._store: Optional[Array] = None
        self._nterms = 0

    def recurrence(self) -> RecurrenceProtocol[Array]:
        """Return the recurrence that computes the coefficients."""
        return self._recurrence

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def operates_in_physical_domain(self) -> bool:
        """Return True if this polynomial operates in physical domain.

        Polynomials that return True expect samples directly from the
        marginal distribution's support (physical domain). Polynomials
        that return False (default) expect samples in canonical domain
        and require a transform wrapper when used with physical samples.

        Returns
        -------
        bool
            True if polynomial operates in physical domain, False otherwise.
        """
        return self._operates_in_physical_domain

    def _get_recursion_coefficients(self, ncoefs: int) -> Array:
        """Compute ``ncoefs`` rows from scratch, bypassing the store.

        Parameters
        ----------
        ncoefs : int
            Number of coefficients to compute.

        Returns
        -------
        Array
            Recursion coefficients. Shape: (ncoefs, 2)
        """
        return self._recurrence.extend(None, ncoefs)

    def set_nterms(self, nterms: int) -> None:
        """Set the number of basis terms.

        Asks the recurrence only for the rows the store lacks; shrinking
        and regrowing within the store computes nothing.

        Parameters
        ----------
        nterms : int
            Number of polynomial terms.
        """
        nstored = 0 if self._store is None else self._store.shape[0]
        if nterms > nstored:
            store = self._recurrence.extend(self._store, nterms)
            if store.shape != (nterms, 2):
                raise ValueError(
                    f"recurrence returned shape {tuple(store.shape)}, "
                    f"expected ({nterms}, 2)"
                )
            self._store = store
        self._nterms = nterms

    def nterms(self) -> int:
        """Return the number of basis terms."""
        return self._nterms

    def recursion_coefficients(self) -> Array:
        """Return the recursion coefficients.

        Returns
        -------
        Array
            Recursion coefficients. Shape: (nterms, 2)
        """
        if self._store is None:
            raise ValueError("Must set nterms before accessing coefficients")
        return self._store[: self._nterms]

    def __call__(self, samples: Array) -> Array:
        """Evaluate basis functions at sample points.

        Parameters
        ----------
        samples : Array
            Sample points in canonical domain. Shape: (1, nsamples)

        Returns
        -------
        Array
            Polynomial values. Shape: (nsamples, nterms)
        """
        if self._store is None:
            raise ValueError("Must set nterms before evaluation")
        return evaluate_orthonormal_polynomial_1d(
            self.recursion_coefficients(), self._bkd, samples
        )

    def jacobian_batch(self, samples: Array) -> Array:
        """Evaluate first derivatives of basis functions.

        Parameters
        ----------
        samples : Array
            Sample points in canonical domain. Shape: (1, nsamples). Must be 2D.

        Returns
        -------
        Array
            First derivatives. Shape: (nsamples, nterms)

        Raises
        ------
        ValueError
            If samples is not 2D with shape (1, nsamples).
        """
        return evaluate_orthonormal_polynomial_derivatives_1d(
            self.recursion_coefficients(), self._bkd, samples, order=1
        )

    def hessian_batch(self, samples: Array) -> Array:
        """Evaluate second derivatives of basis functions.

        Parameters
        ----------
        samples : Array
            Sample points in canonical domain. Shape: (1, nsamples). Must be 2D.

        Returns
        -------
        Array
            Second derivatives. Shape: (nsamples, nterms)

        Raises
        ------
        ValueError
            If samples is not 2D with shape (1, nsamples).
        """
        return evaluate_orthonormal_polynomial_derivatives_1d(
            self.recursion_coefficients(), self._bkd, samples, order=2
        )

    def derivatives(self, samples: Array, order: int) -> Array:
        """Evaluate derivatives of specified order.

        Parameters
        ----------
        samples : Array
            Sample points in canonical domain. Shape: (1, nsamples)
        order : int
            Derivative order. 0 = values, 1 = first derivative, etc.

        Returns
        -------
        Array
            Derivatives. Shape: (nsamples, nterms)
        """
        if order == 0:
            return self(samples)
        return evaluate_orthonormal_polynomial_derivatives_1d(
            self.recursion_coefficients(), self._bkd, samples, order=order
        )

    def gauss_quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Compute Gaussian quadrature rule.

        Parameters
        ----------
        npoints : int
            Number of quadrature points.

        Returns
        -------
        points : Array
            Quadrature points in canonical domain. Shape: (1, npoints)
        weights : Array
            Quadrature weights. Shape: (npoints, 1)
        """
        if self._store is None:
            raise ValueError("Must set nterms before computing quadrature")
        if npoints > self._nterms:
            raise ValueError(
                f"npoints={npoints} > nterms={self._nterms}. "
                "Call set_nterms with a larger value first."
            )
        return self._gauss_quadrature_from_rcoefs(
            npoints, self.recursion_coefficients()
        )

    def _gauss_quadrature_from_rcoefs(
        self, npoints: int, rcoefs: Array
    ) -> Tuple[Array, Array]:
        """Compute Gaussian quadrature from recursion coefficients.

        Forms the Jacobi matrix and computes eigenvalues/eigenvectors.
        The weights are ``b_0^2`` times the squared first eigenvector
        components, so they sum to the measure's total mass ``b_0^2``
        (1 for a probability measure).

        Parameters
        ----------
        npoints : int
            Number of quadrature points.
        rcoefs : Array
            Recursion coefficients.

        Returns
        -------
        points : Array
            Quadrature points. Shape: (1, npoints)
        weights : Array
            Quadrature weights. Shape: (npoints, 1)
        """
        a = rcoefs[:, 0]
        b = rcoefs[:, 1]

        # Form Jacobi matrix
        J = (
            self._bkd.diag(a[:npoints], 0)
            + self._bkd.diag(b[1:npoints], 1)
            + self._bkd.diag(b[1:npoints], -1)
        )
        x, eigvecs = self._bkd.eigh(J)
        w = b[0] ** 2 * eigvecs[0, :] ** 2
        return x[None, :], w[:, None]

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self._recurrence!r}, nterms={self.nterms()})"
        )
