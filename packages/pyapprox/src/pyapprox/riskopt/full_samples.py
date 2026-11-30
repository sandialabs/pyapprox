"""Full-dimensional samples from a design point and quadrature points."""

from typing import List, Optional

from pyapprox.util.backends.protocols import Array, Backend


def assemble_full_samples(
    design_sample: Array,
    quad_samples: Array,
    design_indices: List[int],
    random_indices: List[int],
    nvars_full: int,
    bkd: Backend[Array],
) -> Array:
    """Build full-dimensional samples by combining design + quadrature points.

    Replicates each design variable across all quadrature points and
    fills random variable rows with the quadrature samples. The rows are
    stacked, not written in place, so a gradient flows from the result to
    ``design_sample`` and ``quad_samples``.

    Parameters
    ----------
    design_sample : Array
        Design variable values. Shape ``(n_design, 1)``.
    quad_samples : Array
        Quadrature points for random variables.
        Shape ``(n_random_vars, n_quad_pts)``.
    design_indices : List[int]
        Indices of design variables in the full input vector.
    random_indices : List[int]
        Indices of random variables in the full input vector.
    nvars_full : int
        Total number of variables (design + random).
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Full samples. Shape ``(nvars_full, n_quad_pts)``.

    Raises
    ------
    ValueError
        If the indices do not cover each of the ``nvars_full`` rows exactly
        once.
    """
    if sorted(design_indices + random_indices) != list(range(nvars_full)):
        raise ValueError(
            "design_indices and random_indices must cover each of the "
            f"{nvars_full} variables exactly once, got {design_indices} and "
            f"{random_indices}"
        )
    n_quad = quad_samples.shape[1]
    rows: List[Optional[Array]] = [None] * nvars_full
    for kk, idx in enumerate(design_indices):
        rows[idx] = bkd.repeat(design_sample[kk], n_quad, axis=0)
    for kk, idx in enumerate(random_indices):
        rows[idx] = quad_samples[kk]
    return bkd.stack([row for row in rows if row is not None], axis=0)
