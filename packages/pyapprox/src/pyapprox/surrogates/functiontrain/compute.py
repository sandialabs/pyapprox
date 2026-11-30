"""FunctionTrain evaluation and derivative sweeps on cached basis matrices.

Basis matrices are computed once per unique Basis object and reused across
all positions within cores. Caching uses id(basis_object) as key, which is
safe because the Basis objects are owned by expansions inside the
FunctionTrain, which outlives the cache.

The derivative functions follow the tensor-train sweep. With core values
F_k(x_k) of shape (r_k, r_{k+1}, nsamples, nqoi), the left products
L_k = F_0 ... F_k and right products R_k = F_k ... F_{d-1} give, for a
perturbation dF_k of one core,

    df = sum_k L_{k-1} dF_k R_{k+1}            (jvp)

and, for a cotangent w of the output, the core cotangent

    C_k[i, j] = w * L_{k-1}[i] * R_{k+1}[j]      (vjp)

which contracts with a core's parameter or input derivative. Each costs
about one evaluation of the train; neither forms the Jacobian. The
parameter functions assume every trainable expansion is linear in its
coefficients (values Phi @ coef).
"""

from collections import defaultdict
from typing import Dict, Generic, List, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.surrogates.functiontrain.core import FunctionTrainCore
from pyapprox.util.backends.protocols import Array, Backend

BasisCache = Dict[int, Array]


@runtime_checkable
class _BasisMatrixSourceProtocol(Protocol, Generic[Array]):
    """A univariate basis, evaluated as a basis matrix."""

    def __call__(self, samples: Array) -> Array:
        """Basis matrix at ``samples`` (1, nsamples): shape (nsamples, nterms)."""
        ...


@runtime_checkable
class SharedBasisExpansionProtocol(Protocol, Generic[Array]):
    """An expansion whose basis can be shared and cached by identity.

    Expansions without one (a constant) are evaluated directly.
    """

    def get_basis(self) -> _BasisMatrixSourceProtocol[Array]:
        """The basis object; equal identities share a basis matrix."""
        ...


def cache_basis_matrices(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    bkd: Backend[Array],
) -> BasisCache[Array]:
    """Build a deduplicated cache of basis matrices for all cores.

    Iterates all expansion positions across all cores and evaluates each
    unique Basis object exactly once. Expansions that are not
    :class:`SharedBasisExpansionProtocol` (e.g., ConstantExpansion) are
    skipped since they don't benefit from caching.

    Parameters
    ----------
    cores : List[FunctionTrainCore]
        FT cores.
    samples : Array
        Input samples. Shape: (nvars, nsamples)
    bkd : Backend

    Returns
    -------
    BasisCache
        Dict mapping id(basis) to basis_matrix of shape (nsamples, nterms).
    """
    cache: BasisCache[Array] = {}
    for kk, core in enumerate(cores):
        sample_1d = samples[kk : kk + 1]
        r_left, r_right = core.ranks()
        for ii in range(r_left):
            for jj in range(r_right):
                bexp = core.get_basisexp(ii, jj)
                if not isinstance(bexp, SharedBasisExpansionProtocol):
                    continue
                basis = bexp.get_basis()
                key = id(basis)
                if key not in cache:
                    cache[key] = basis(sample_1d)
    return cache


def core_eval_cached(
    core: FunctionTrainCore[Array],
    sample_1d: Array,
    cache: BasisCache[Array],
    bkd: Backend[Array],
) -> Array:
    """Evaluate core tensor using cached basis matrices.

    Groups expansions by basis identity for one batched contraction per
    basis. Expansions that are not :class:`SharedBasisExpansionProtocol`
    (e.g., ConstantExpansion) are evaluated directly.

    Parameters
    ----------
    core : FunctionTrainCore
    sample_1d : Array
        Shape: (1, nsamples)
    cache : BasisCache
        Pre-computed basis matrices from cache_basis_matrices.
    bkd : Backend

    Returns
    -------
    Array
        Shape: (r_left, r_right, nsamples, nqoi)
    """
    r_left, r_right = core.ranks()
    nsamples = sample_1d.shape[1]
    nqoi = core.nqoi()

    # Group expansions by basis identity for batched contraction
    groups: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    entries: Dict[Tuple[int, int], Array] = {}
    for ii in range(r_left):
        for jj in range(r_right):
            bexp = core.get_basisexp(ii, jj)
            if isinstance(bexp, SharedBasisExpansionProtocol):
                groups[id(bexp.get_basis())].append((ii, jj))
            else:
                # No basis to cache (e.g., a constant): (nsamples, nqoi)
                entries[(ii, jj)] = bexp(sample_1d).T

    for basis_id, members in groups.items():
        basis_matrix = cache[basis_id]  # (nsamples, nterms)
        # (group_size, nterms, nqoi)
        coefs = bkd.stack(
            [core.get_basisexp(ii, jj).get_coefficients() for ii, jj in members],
            axis=0,
        )
        # (group_size, nsamples, nqoi)
        vals = bkd.einsum("np,mpq->mnq", basis_matrix, coefs)
        for idx, position in enumerate(members):
            entries[position] = vals[idx]

    ordered = [entries[(ii, jj)] for ii in range(r_left) for jj in range(r_right)]
    return bkd.reshape(bkd.stack(ordered, axis=0), (r_left, r_right, nsamples, nqoi))


def ft_eval_cached(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    bkd: Backend[Array],
) -> Array:
    """Evaluate FunctionTrain using cached basis matrices.

    Parameters
    ----------
    cores : List[FunctionTrainCore]
    samples : Array
        Shape: (nvars, nsamples)
    cache : BasisCache
    bkd : Backend

    Returns
    -------
    Array
        Shape: (nqoi, nsamples)
    """
    lefts = left_products(core_values(cores, samples, cache, bkd), bkd)
    return value_from_left_products(lefts)


def core_values(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    bkd: Backend[Array],
) -> List[Array]:
    """Each core evaluated at its variable's samples.

    Returns
    -------
    List[Array]
        One per core, shape (r_k, r_{k+1}, nsamples, nqoi).
    """
    return [
        core_eval_cached(core, samples[kk : kk + 1], cache, bkd)
        for kk, core in enumerate(cores)
    ]


def left_products(values: List[Array], bkd: Backend[Array]) -> List[Array]:
    """The forward sweep: ``lefts[k] = F_0 ... F_k``.

    Returns
    -------
    List[Array]
        One per core, shape (1, r_{k+1}, nsamples, nqoi); the last is the
        train's value.
    """
    lefts = [values[0]]
    for value in values[1:]:
        lefts.append(bkd.einsum("ijnq,jmnq->imnq", lefts[-1], value))
    return lefts


def right_products(values: List[Array], bkd: Backend[Array]) -> List[Array]:
    """The backward sweep: ``rights[k] = F_k ... F_{d-1}``.

    Returns
    -------
    List[Array]
        One per core, shape (r_k, 1, nsamples, nqoi).
    """
    rights = [values[-1]]
    for value in reversed(values[:-1]):
        rights.append(bkd.einsum("ijnq,jmnq->imnq", value, rights[-1]))
    return rights[::-1]


def value_from_left_products(lefts: List[Array]) -> Array:
    """The train's value from its forward sweep: shape (nqoi, nsamples)."""
    return lefts[-1][0, 0].T


def _environments(
    lefts: List[Array], rights: List[Array], kk: int, bkd: Backend[Array]
) -> Tuple[Array, Array]:
    """What core ``kk`` is multiplied by on each side.

    Returns
    -------
    left : Array
        ``L_{k-1}``, shape (r_k, nsamples, nqoi); ones for the first core.
    right : Array
        ``R_{k+1}``, shape (r_{k+1}, nsamples, nqoi); ones for the last.
    """
    nsamples, nqoi = lefts[0].shape[2], lefts[0].shape[3]
    if kk == 0:
        left = bkd.ones((1, nsamples, nqoi))
    else:
        left = lefts[kk - 1][0]
    if kk == len(lefts) - 1:
        right = bkd.ones((1, nsamples, nqoi))
    else:
        right = rights[kk + 1][:, 0]
    return left, right


def sweep_jvp(
    lefts: List[Array],
    rights: List[Array],
    perturbations: List[Optional[Array]],
    bkd: Backend[Array],
) -> Array:
    """The train's change when core ``k`` changes by ``perturbations[k]``.

    Parameters
    ----------
    perturbations : List[Optional[Array]]
        One per core, shape (r_k, r_{k+1}, nsamples, nqoi), or None for a
        core that does not change.

    Returns
    -------
    Array
        ``sum_k L_{k-1} dF_k R_{k+1}``, shape (nqoi, nsamples).
    """
    nsamples, nqoi = lefts[0].shape[2], lefts[0].shape[3]
    total = bkd.zeros((nsamples, nqoi))
    for kk, perturbation in enumerate(perturbations):
        if perturbation is None:
            continue
        left, right = _environments(lefts, rights, kk, bkd)
        total = total + bkd.einsum("inq,ijnq,jnq->nq", left, perturbation, right)
    return total.T


def sweep_cotangents(
    lefts: List[Array],
    rights: List[Array],
    cotangent: Array,
    bkd: Backend[Array],
) -> List[Array]:
    """The output cotangent pulled back onto each core.

    Parameters
    ----------
    cotangent : Array
        Weights on the train's outputs, shape (nqoi, nsamples).

    Returns
    -------
    List[Array]
        One per core, ``C_k[i, j] = w * L_{k-1}[i] * R_{k+1}[j]``, shape
        (r_k, r_{k+1}, nsamples, nqoi): the change of ``<w, f>`` per unit
        change of each entry of each core's value.
    """
    weights = cotangent.T  # (nsamples, nqoi)
    cotangents = []
    for kk in range(len(lefts)):
        left, right = _environments(lefts, rights, kk, bkd)
        cotangents.append(bkd.einsum("nq,inq,jnq->ijnq", weights, left, right))
    return cotangents


def _trainable_positions(
    core: FunctionTrainCore[Array],
) -> List[Tuple[int, int]]:
    """The core's trainable expansions, in parameter order (row-major)."""
    r_left, r_right = core.ranks()
    return [
        (ii, jj)
        for ii in range(r_left)
        for jj in range(r_right)
        if core.get_basisexp(ii, jj).nparams() > 0
    ]


def _basis_matrix(
    core: FunctionTrainCore[Array],
    ii: int,
    jj: int,
    sample_1d: Array,
    cache: BasisCache[Array],
) -> Array:
    """The basis matrix of expansion (ii, jj): shape (nsamples, nterms)."""
    bexp = core.get_basisexp(ii, jj)
    if isinstance(bexp, SharedBasisExpansionProtocol):
        return cache[id(bexp.get_basis())]
    return bexp.basis_matrix(sample_1d)


def params_vjp(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    cotangents: List[Array],
    bkd: Backend[Array],
) -> Array:
    """``J^T w`` for the train's parameter Jacobian ``J``, without forming J.

    Parameters
    ----------
    cotangents : List[Array]
        :func:`sweep_cotangents` of the output weights ``w``.

    Returns
    -------
    Array
        Shape (nparams,), in the train's parameter order: for each core,
        each trainable expansion's ``Phi^T C[i, j]`` (nterms, nqoi)
        flattened row-major.
    """
    blocks: List[Array] = []
    for kk, core in enumerate(cores):
        for ii, jj in _trainable_positions(core):
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            block = bkd.einsum("np,nq->pq", phi, cotangents[kk][ii, jj])
            blocks.append(bkd.flatten(block))
    if not blocks:
        return bkd.zeros((0,))
    return bkd.concatenate(blocks, axis=0)


def params_perturbations(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    direction: Array,
    bkd: Backend[Array],
) -> List[Optional[Array]]:
    """Each core's change for a change ``direction`` of the parameters.

    Parameters
    ----------
    direction : Array
        Shape (nparams,), in the train's parameter order.

    Returns
    -------
    List[Optional[Array]]
        One per core, shape (r_k, r_{k+1}, nsamples, nqoi), or None for a
        core with no trainable expansion; input to :func:`sweep_jvp`.
    """
    nsamples = samples.shape[1]
    perturbations: List[Optional[Array]] = []
    offset = 0
    for kk, core in enumerate(cores):
        positions = _trainable_positions(core)
        if not positions:
            perturbations.append(None)
            continue
        r_left, r_right = core.ranks()
        nqoi = core.nqoi()
        entries: Dict[Tuple[int, int], Array] = {}
        for ii, jj in positions:
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            nterms = phi.shape[1]
            coef = bkd.reshape(
                direction[offset : offset + nterms * nqoi], (nterms, nqoi)
            )
            entries[(ii, jj)] = phi @ coef
            offset += nterms * nqoi
        zeros = bkd.zeros((nsamples, nqoi))
        ordered = [
            entries.get((ii, jj), zeros)
            for ii in range(r_left)
            for jj in range(r_right)
        ]
        perturbations.append(
            bkd.reshape(bkd.stack(ordered, axis=0), (r_left, r_right, nsamples, nqoi))
        )
    return perturbations


def ft_jacobian_wrt_params_cached(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    bkd: Backend[Array],
) -> Array:
    """Compute FT Jacobian w.r.t. params using cached basis matrices.

    Assembles the Jacobian from one forward and one backward sweep. A loss
    gradient needs only ``J^T w``; use :func:`params_vjp`, which does not
    form it.

    Parameters
    ----------
    cores : List[FunctionTrainCore]
    samples : Array
        Shape: (nvars, nsamples)
    cache : BasisCache
    bkd : Backend

    Returns
    -------
    Array
        Shape: (nsamples, nqoi, nparams)
    """
    nsamples = samples.shape[1]
    nqoi = cores[0].nqoi()
    values = core_values(cores, samples, cache, bkd)
    lefts, rights = left_products(values, bkd), right_products(values, bkd)
    # Each output's coefficients enter only that output:
    # d f_q / d c_{l, q'} = L R phi_l if q == q', so the block is q-diagonal.
    eye = bkd.eye(nqoi)
    blocks: List[Array] = []
    for kk, core in enumerate(cores):
        left, right = _environments(lefts, rights, kk, bkd)
        for ii, jj in _trainable_positions(core):
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            weight = left[ii] * right[jj]  # (nsamples, nqoi)
            block = bkd.einsum("nq,np,qr->nqpr", weight, phi, eye)
            blocks.append(bkd.reshape(block, (nsamples, nqoi, -1)))
    if not blocks:
        return bkd.zeros((nsamples, nqoi, 0))
    return bkd.concatenate(blocks, axis=2)
