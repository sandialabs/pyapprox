"""The weighted sum every quadrature rule's ``integrate`` computes."""

from pyapprox.util.backends.protocols import Array, Backend


def quadrature_sum(values: Array, weights: Array, bkd: Backend[Array]) -> Array:
    """Return the quadrature estimate sum_i w_i f(x_i), one row per QoI.

    Parameters
    ----------
    values : Array
        Function values at the quadrature samples. Shape: (nqoi, nsamples)
    weights : Array
        Quadrature weights. Shape: (nsamples,)
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        The estimate. Shape: (nqoi, 1)

    Raises
    ------
    ValueError
        If ``values`` is not 2D with one column per weight. A function
        returning (nsamples, nqoi) would otherwise broadcast against the
        weights into a wrong result without an error.
    """
    if values.ndim != 2 or values.shape[1] != weights.shape[0]:
        raise ValueError(
            f"values must have shape (nqoi, {weights.shape[0]}), "
            f"got {tuple(values.shape)}"
        )
    return bkd.reshape(bkd.dot(values, weights), (values.shape[0], 1))
