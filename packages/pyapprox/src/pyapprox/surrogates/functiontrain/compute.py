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

and, for a cotangent w of the output, the pullback onto entry (i, j) of
core k, ``w * L_{k-1}[i] * R_{k+1}[j]``, which contracts with that
entry's parameter derivative (vjp). Each costs about one evaluation of
the train; neither forms the Jacobian. Perturbations list only the
entries that change and the vjp contracts only trainable entries, so
entries a change cannot reach cost nothing. The parameter functions
assume every trainable expansion is linear in its coefficients (values
Phi @ coef).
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


CorePerturbation = Dict[Tuple[int, int], Array]
"""A change of one core's value: its changed entries only, (ii, jj) ->
(nsamples, nqoi). An entry not listed does not change."""


def _environments(
    lefts: List[Array], rights: List[Array], kk: int
) -> Tuple[Optional[Array], Optional[Array]]:
    """What core ``kk`` is multiplied by on each side.

    Returns
    -------
    left : Optional[Array]
        ``L_{k-1}``, shape (r_k, nsamples, nqoi); None for the first core,
        which has nothing on its left.
    right : Optional[Array]
        ``R_{k+1}``, shape (r_{k+1}, nsamples, nqoi); None for the last.
    """
    left = None if kk == 0 else lefts[kk - 1][0]
    right = None if kk == len(lefts) - 1 else rights[kk + 1][:, 0]
    return left, right


def _entry_weight(
    left: Optional[Array], right: Optional[Array], ii: int, jj: int
) -> Optional[Array]:
    """``L[ii] * R[jj]`` (nsamples, nqoi); None when both sides are absent
    (a one-core train), where the weight is one."""
    if left is None:
        return None if right is None else right[jj]
    return left[ii] if right is None else left[ii] * right[jj]


def _weighted(
    entry: Array,
    left: Optional[Array],
    right: Optional[Array],
    ii: int,
    jj: int,
) -> Array:
    """``L[ii] * entry * R[jj]`` (nsamples, nqoi), skipping absent sides."""
    if left is not None:
        entry = left[ii] * entry
    if right is not None:
        entry = entry * right[jj]
    return entry


def sweep_jvp(
    lefts: List[Array],
    rights: List[Array],
    perturbations: List[CorePerturbation[Array]],
    bkd: Backend[Array],
) -> Array:
    """The train's change when core ``k`` changes by ``perturbations[k]``.

    Only the listed entries are contracted, so entries that do not change
    cost nothing.

    Parameters
    ----------
    perturbations : List[CorePerturbation]
        One per core: its changed entries.

    Returns
    -------
    Array
        ``sum_k L_{k-1} dF_k R_{k+1}``, shape (nqoi, nsamples).
    """
    terms: List[Array] = []
    for kk, perturbation in enumerate(perturbations):
        left, right = _environments(lefts, rights, kk)
        for (ii, jj), entry in perturbation.items():
            terms.append(_weighted(entry, left, right, ii, jj))
    if not terms:
        nsamples, nqoi = lefts[0].shape[2], lefts[0].shape[3]
        return bkd.zeros((nqoi, nsamples))
    return bkd.sum(bkd.stack(terms, axis=0), axis=0).T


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
    lefts: List[Array],
    rights: List[Array],
    cotangent: Array,
    bkd: Backend[Array],
) -> Array:
    """``J^T w`` for the train's parameter Jacobian ``J``, without forming J.

    The cotangent is folded into each core's left product once, and only
    trainable expansions are contracted:
    ``Phi^T (w * L[i] * R[j])`` per trainable entry (i, j).

    Parameters
    ----------
    lefts, rights : List[Array]
        The forward and backward sweeps at ``samples``.
    cotangent : Array
        Weights ``w`` on the train's outputs, shape (nqoi, nsamples).

    Returns
    -------
    Array
        Shape (nparams,), in the train's parameter order: for each core,
        each trainable expansion's (nterms, nqoi) block flattened
        row-major.
    """
    weights = cotangent.T  # (nsamples, nqoi)
    blocks: List[Array] = []
    for kk, core in enumerate(cores):
        positions = _trainable_positions(core)
        if not positions:
            continue
        left, right = _environments(lefts, rights, kk)
        # w folded into the left product: (r_k, nsamples, nqoi)
        weighted_left = weights[None] if left is None else weights[None] * left
        for ii, jj in positions:
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            pulled = _weighted(weighted_left[ii], None, right, ii, jj)
            blocks.append(bkd.flatten(bkd.einsum("np,nq->pq", phi, pulled)))
    if not blocks:
        return bkd.zeros((0,))
    return bkd.concatenate(blocks, axis=0)


def params_perturbations(
    cores: List[FunctionTrainCore[Array]],
    samples: Array,
    cache: BasisCache[Array],
    direction: Array,
    bkd: Backend[Array],
) -> List[CorePerturbation[Array]]:
    """Each core's change for a change ``direction`` of the parameters.

    Only trainable expansions change; the others are not listed.

    Parameters
    ----------
    direction : Array
        Shape (nparams,), in the train's parameter order.

    Returns
    -------
    List[CorePerturbation]
        One per core, ``Phi @ dcoef`` per trainable entry; input to
        :func:`sweep_jvp`.
    """
    perturbations: List[CorePerturbation[Array]] = []
    offset = 0
    for kk, core in enumerate(cores):
        nqoi = core.nqoi()
        entries: CorePerturbation[Array] = {}
        for ii, jj in _trainable_positions(core):
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            nterms = phi.shape[1]
            coef = bkd.reshape(
                direction[offset : offset + nterms * nqoi], (nterms, nqoi)
            )
            entries[(ii, jj)] = phi @ coef
            offset += nterms * nqoi
        perturbations.append(entries)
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
    # d f_q / d c_{l, q'} = L R phi_l if q == q', so for nqoi > 1 the dense
    # block is q-diagonal; its zeros are part of this dense return.
    eye = bkd.eye(nqoi) if nqoi > 1 else None
    blocks: List[Array] = []
    for kk, core in enumerate(cores):
        left, right = _environments(lefts, rights, kk)
        for ii, jj in _trainable_positions(core):
            phi = _basis_matrix(core, ii, jj, samples[kk : kk + 1], cache)
            weight = _entry_weight(left, right, ii, jj)  # (nsamples, nqoi)
            # (nsamples, nqoi, nterms)
            weighted = (
                phi[:, None, :]
                if weight is None
                else weight[:, :, None] * phi[:, None, :]
            )
            if eye is None:
                blocks.append(weighted)
            else:
                block = bkd.einsum("nqp,qr->nqpr", weighted, eye)
                blocks.append(bkd.reshape(block, (nsamples, nqoi, -1)))
    if not blocks:
        return bkd.zeros((nsamples, nqoi, 0))
    return bkd.concatenate(blocks, axis=2)


def core_input_derivatives(
    cores: List[FunctionTrainCore[Array]], samples: Array
) -> List[Array]:
    """Each core's derivative with respect to its own variable.

    Returns
    -------
    List[Array]
        One per core, ``dF_k/dx_k``, shape (r_k, r_{k+1}, nsamples, nqoi).
    """
    return [
        core.jacobian_wrt_input(samples[kk : kk + 1]) for kk, core in enumerate(cores)
    ]


def input_jacobian(
    lefts: List[Array],
    rights: List[Array],
    derivatives: List[Array],
    bkd: Backend[Array],
) -> Array:
    """The train's Jacobian with respect to its inputs.

    Input k enters only core k, so column k is the one contraction
    ``L_{k-1} dF_k/dx_k R_{k+1}``; all columns cost about one evaluation.

    Parameters
    ----------
    derivatives : List[Array]
        :func:`core_input_derivatives` at the samples.

    Returns
    -------
    Array
        Shape (nsamples, nqoi, nvars).
    """
    columns = []
    for kk, derivative in enumerate(derivatives):
        left, right = _environments(lefts, rights, kk)
        # Contract the right side first: (r_k, nsamples, nqoi)
        if right is None:
            partial = derivative[:, 0]
        else:
            partial = bkd.einsum("ijnq,jnq->inq", derivative, right)
        columns.append(
            partial[0] if left is None else bkd.einsum("inq,inq->nq", left, partial)
        )
    return bkd.stack(columns, axis=2)


def input_perturbations(
    derivatives: List[Array], direction: Array
) -> List[CorePerturbation[Array]]:
    """Each core's change for a change ``direction`` of one sample.

    Parameters
    ----------
    derivatives : List[Array]
        :func:`core_input_derivatives` at a single sample.
    direction : Array
        Shape (nvars, 1).

    Returns
    -------
    List[CorePerturbation]
        ``dF_k/dx_k * direction[k]`` for every entry of each core; input
        to :func:`sweep_jvp`.
    """
    perturbations: List[CorePerturbation[Array]] = []
    for kk, derivative in enumerate(derivatives):
        r_left, r_right = derivative.shape[0], derivative.shape[1]
        perturbations.append(
            {
                (ii, jj): derivative[ii, jj] * direction[kk, 0]
                for ii in range(r_left)
                for jj in range(r_right)
            }
        )
    return perturbations
