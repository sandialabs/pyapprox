"""FunctionTrain - tensor train decomposition surrogate."""

from typing import Dict, Generic, List, Self

from pyapprox.functions._field_types import validate_sample
from pyapprox.functions.derivatives import Derivatives
from pyapprox.surrogates.functiontrain.compute import (
    cache_basis_matrices,
    core_input_derivatives,
    ft_eval_cached,
    ft_jacobian_wrt_params_cached,
    input_jacobian,
    input_perturbations,
    left_products,
    right_products,
    sweep_jvp,
    value_from_left_products,
)
from pyapprox.surrogates.functiontrain.core import FunctionTrainCore
from pyapprox.util.backends.protocols import Array, Backend


class FunctionTrain(Generic[Array]):
    """Function train tensor decomposition surrogate.

    Represents a multivariate function as a sequence of univariate
    basis expansions connected via tensor contractions:

        f(x_1, ..., x_d) = G_1(x_1) · G_2(x_2) · ... · G_d(x_d)

    where each G_i is a matrix of univariate basis expansions.

    Parameters
    ----------
    cores : List[FunctionTrainCore]
        List of cores, one per input variable.
        - cores[0].ranks() must be (1, r_1)
        - cores[-1].ranks() must be (r_{d-1}, 1)
        - cores[i].ranks()[1] == cores[i+1].ranks()[0] for interior cores
    bkd : Backend[Array]
        Computational backend.
    nqoi : int
        Number of quantities of interest. Default: 1.

    Notes
    -----
    Derivatives with respect to the inputs are declared by
    :meth:`derivatives`: a Jacobian (single and batch) and a
    Jacobian-vector product when every expansion has an input Jacobian,
    none otherwise. Parameter derivatives are the named
    ``jacobian_wrt_params`` methods.
    """

    def __init__(
        self,
        cores: List[FunctionTrainCore[Array]],
        bkd: Backend[Array],
        nqoi: int = 1,
    ):
        self._cores = cores
        self._bkd = bkd
        self._nqoi = nqoi
        self._validate_ranks()
        self._derivs: Derivatives[Array] = (
            Derivatives.first_order(
                self._jacobian, jvp=self._jvp, jacobian_batch=self._jacobian_batch
            )
            if all(core.supports_input_jacobian() for core in cores)
            else Derivatives.none()
        )

    def _validate_ranks(self) -> None:
        """Validate that core ranks are compatible."""
        if len(self._cores) == 0:
            raise ValueError("FunctionTrain requires at least one core")

        # First core must have left rank = 1
        if self._cores[0].ranks()[0] != 1:
            raise ValueError(
                f"First rank of first core must be 1, got {self._cores[0].ranks()[0]}"
            )

        # Last core must have right rank = 1
        if self._cores[-1].ranks()[1] != 1:
            raise ValueError(
                f"Second rank of last core must be 1, got {self._cores[-1].ranks()[1]}"
            )

        # Interior cores must have matching ranks
        for ii in range(len(self._cores) - 1):
            r_right = self._cores[ii].ranks()[1]
            r_left_next = self._cores[ii + 1].ranks()[0]
            if r_right != r_left_next:
                raise ValueError(
                    f"Core {ii} right rank ({r_right}) doesn't match "
                    f"core {ii + 1} left rank ({r_left_next})"
                )

    def bkd(self) -> Backend[Array]:
        """Return computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return number of input variables."""
        return len(self._cores)

    def nqoi(self) -> int:
        """Return number of quantities of interest."""
        return self._nqoi

    def nparams(self) -> int:
        """Return total number of parameters across all cores."""
        return sum(core.nparams() for core in self._cores)

    def cores(self) -> List[FunctionTrainCore[Array]]:
        """Return list of cores."""
        return self._cores

    def derivatives(self) -> Derivatives[Array]:
        """Derivatives with respect to the inputs (see the class Notes)."""
        return self._derivs

    def _core_values(self, samples: Array) -> List[Array]:
        """Each core at its variable's samples, (r_k, r_{k+1}, nsamples, nqoi)."""
        return [core(samples[kk : kk + 1]) for kk, core in enumerate(self._cores)]

    def __call__(self, samples: Array) -> Array:
        """Evaluate FunctionTrain at samples.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Values at samples. Shape: (nqoi, nsamples)
        """
        lefts = left_products(self._core_values(samples), self._bkd)
        return value_from_left_products(lefts)

    def with_params(self, params: Array) -> Self:
        """Return NEW FunctionTrain with given parameters.

        Parameters
        ----------
        params : Array
            Flattened parameters. Shape: (nparams,) or (nparams, 1)

        Returns
        -------
        Self
            New FunctionTrain with parameters set.
        """
        params_flat = self._bkd.flatten(params)
        if params_flat.shape[0] != self.nparams():
            raise ValueError(
                f"Expected {self.nparams()} params, got {params_flat.shape[0]}"
            )

        # Distribute params to cores
        new_cores = []
        idx = 0
        for core in self._cores:
            core_nparams = core.nparams()
            core_params = params_flat[idx : idx + core_nparams]
            new_cores.append(core.with_params(core_params))
            idx += core_nparams

        return self.__class__(
            cores=new_cores,
            bkd=self._bkd,
            nqoi=self._nqoi,
        )

    def with_cores(self, cores: List[FunctionTrainCore[Array]]) -> Self:
        """Return NEW FunctionTrain with given cores.

        Parameters
        ----------
        cores : List[FunctionTrainCore]
            New cores to use.

        Returns
        -------
        Self
            New FunctionTrain with given cores.
        """
        return self.__class__(
            cores=cores,
            bkd=self._bkd,
            nqoi=self._nqoi,
        )

    def _flatten_params(self) -> Array:
        """Flatten all core parameters to single vector.

        Returns
        -------
        Array
            Flattened parameters. Shape: (nparams,)
        """
        return self._bkd.hstack([core._flatten_params() for core in self._cores])

    # =========================================================================
    # Per-core Jacobian methods for Alternating Least Squares
    # =========================================================================

    def _eval_left_cores(self, core_id: int, samples: Array) -> Array:
        """Evaluate product of cores [0, core_id).

        Parameters
        ----------
        core_id : int
            Core index (must be > 0).
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Left product. Shape: (1, r_{core_id-1}, nsamples, nqoi)
        """
        if core_id < 1 or core_id >= self.nvars():
            raise ValueError(f"core_id must be in [1, nvars-1], got {core_id}")

        values = self._cores[0](samples[:1])
        for ii in range(1, core_id):
            values = self._bkd.einsum(
                "ijkl, jmkl->imkl",
                values,
                self._cores[ii](samples[ii : ii + 1]),
            )
        return values

    def _eval_right_cores(self, core_id: int, samples: Array) -> Array:
        """Evaluate product of cores [core_id+1, nvars).

        Parameters
        ----------
        core_id : int
            Core index (must be < nvars-1).
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Right product. Shape: (r_{core_id+1}, 1, nsamples, nqoi)
        """
        if core_id >= self.nvars() - 1 or core_id < 0:
            raise ValueError(f"core_id must be in [0, nvars-2], got {core_id}")

        values = self._cores[core_id + 1](samples[core_id + 1 : core_id + 2])
        for ii in range(core_id + 2, self.nvars()):
            values = self._bkd.einsum(
                "ijkl, jmkl->imkl",
                values,
                self._cores[ii](samples[ii : ii + 1]),
            )
        return values

    def _core_function_jacobians(
        self, core_id: int, samples: Array
    ) -> List[List[Array]]:
        """Get basis matrices for all basis expansions in a core.

        Parameters
        ----------
        core_id : int
            Core index.
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        List[List[Array]]
            2D list of basis matrices. Shape: [r_left][r_right]
            Each matrix has shape (nsamples, nterms).
        """
        core = self._cores[core_id]
        r_left, r_right = core.ranks()
        sample_1d = samples[core_id : core_id + 1]

        jacs: List[List[Array]] = []
        for ii in range(r_left):
            row: List[Array] = []
            for jj in range(r_right):
                row.append(core.basis_matrix(sample_1d, ii, jj))
            jacs.append(row)
        return jacs

    def _core_jacobian(self, samples: Array, core_id: int) -> List[Array]:
        """Compute Jacobian of output w.r.t. core parameters.

        This is used by ALS to solve local least squares problems.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)
        core_id : int
            Which core to compute Jacobian for.

        Returns
        -------
        List[Array]
            List of Jacobians, one per QoI.
            Each has shape (nsamples, nparams_this_core).
        """
        if core_id == 0:
            return self._first_core_jacobian(samples)
        if core_id < self.nvars() - 1:
            return self._interior_core_jacobian(samples, core_id)
        return self._final_core_jacobian(samples)

    def _first_core_jacobian(self, samples: Array) -> List[Array]:
        """Jacobian for first core (only right product).

        Shape: f = G_0 · R where R = G_1 · G_2 · ... · G_{d-1}
        df/dG_0[0,j] = R[j,0] * basis_j

        Includes all basis functions (even constants) for correct lstsq solution.
        """
        core = self._cores[0]
        _, r_right = core.ranks()
        fun_jacs = self._core_function_jacobians(0, samples)
        Rmat = self._eval_right_cores(0, samples)  # (r_right, 1, nsamples, nqoi)

        jacs = []
        for qq in range(self.nqoi()):
            jac_parts = []
            for jj in range(r_right):
                # R[jj, 0, :, qq] has shape (nsamples,)
                # fun_jacs[0][jj] has shape (nsamples, nterms)
                jac_parts.append(Rmat[jj, 0, :, qq : qq + 1] * fun_jacs[0][jj])
            jacs.append(self._bkd.hstack(jac_parts))
        return jacs

    def _interior_core_jacobian(self, samples: Array, core_id: int) -> List[Array]:
        """Jacobian for interior core (both left and right products).

        Shape: f = L · G_k · R
        df/dG_k[i,j] = L[0,i] * R[j,0] * basis_{i,j}

        Includes all basis functions (even constants) for correct lstsq solution.
        """
        core = self._cores[core_id]
        r_left, r_right = core.ranks()
        Lmat = self._eval_left_cores(core_id, samples)  # (1, r_left, nsamples, nqoi)
        fun_jacs = self._core_function_jacobians(core_id, samples)
        Rmat = self._eval_right_cores(core_id, samples)  # (r_right, 1, nsamples, nqoi)

        jacs = []
        for qq in range(self.nqoi()):
            jac_parts = []
            for ii in range(r_left):
                for jj in range(r_right):
                    # L[0,ii,:,qq] * R[jj,0,:,qq] has shape (nsamples,)
                    # fun_jacs[ii][jj] has shape (nsamples, nterms)
                    weight = (Lmat[0, ii, :, qq] * Rmat[jj, 0, :, qq])[:, None]
                    jac_parts.append(weight * fun_jacs[ii][jj])
            jacs.append(self._bkd.hstack(jac_parts))
        return jacs

    def _final_core_jacobian(self, samples: Array) -> List[Array]:
        """Jacobian for final core (only left product).

        Shape: f = L · G_{d-1} where L = G_0 · G_1 · ... · G_{d-2}
        df/dG_{d-1}[i,0] = L[0,i] * basis_i

        Includes all basis functions (even constants) for correct lstsq solution.
        """
        core = self._cores[self.nvars() - 1]
        r_left, _ = core.ranks()
        Lmat = self._eval_left_cores(
            self.nvars() - 1, samples
        )  # (1, r_left, nsamples, nqoi)
        fun_jacs = self._core_function_jacobians(self.nvars() - 1, samples)

        jacs = []
        for qq in range(self.nqoi()):
            jac_parts = []
            for ii in range(r_left):
                # L[0,ii,:,qq] has shape (nsamples,)
                # fun_jacs[ii][0] has shape (nsamples, nterms)
                jac_parts.append(Lmat[0, ii, :, qq : qq + 1] * fun_jacs[ii][0])
            jacs.append(self._bkd.hstack(jac_parts))
        return jacs

    # =========================================================================
    # Full Jacobian w.r.t. parameters for gradient-based optimization
    # =========================================================================

    def jacobian_wrt_params(self, samples: Array) -> Array:
        """Compute Jacobian of output w.r.t. ALL trainable parameters.

        This is used for gradient-based optimization (MSEFitter).
        Uses the forward-backward sweep algorithm for efficiency.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Jacobian. Shape: (nsamples, nqoi, nparams)

        Notes
        -----
        The gradient computation uses:
            df/d(theta_k) = F_{<k} * dF_k/d(theta) * F_{>k}

        where F_{<k} is the left product and F_{>k} is the right product.
        Each trainable expansion contributes its q-diagonal block
        directly, so nothing of the size of a whole core's parameter
        Jacobian is formed. A loss gradient needs only ``J^T w``: see
        :func:`~pyapprox.surrogates.functiontrain.compute.params_vjp`.
        """
        cache = cache_basis_matrices(self._cores, samples, self._bkd)
        return ft_jacobian_wrt_params_cached(self._cores, samples, cache, self._bkd)

    # =========================================================================
    # Jacobian w.r.t. input variables
    # =========================================================================

    def _refuse_without_input_jacobian(self) -> None:
        if self._derivs.jacobian is None:
            raise RuntimeError(
                "input Jacobian is unavailable: an expansion has no input "
                "Jacobian; check derivatives() before calling"
            )

    def _sweeps(self, samples: Array) -> "tuple[List[Array], List[Array]]":
        """The forward and backward sweeps at ``samples``."""
        values = self._core_values(samples)
        return left_products(values, self._bkd), right_products(values, self._bkd)

    def _jacobian_batch(self, samples: Array) -> Array:
        """Jacobian of the output w.r.t. the inputs, at each sample.

        Input k enters only core k, so column k is the one contraction
        ``L_{k-1} dG_k/dx_k R_{k+1}``; all columns together cost about one
        evaluation of the train.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Jacobian. Shape: (nsamples, nqoi, nvars)
        """
        self._refuse_without_input_jacobian()
        lefts, rights = self._sweeps(samples)
        derivatives = core_input_derivatives(self._cores, samples)
        return input_jacobian(lefts, rights, derivatives, self._bkd)

    def _jacobian(self, sample: Array) -> Array:
        """Jacobian at a single sample (nvars, 1). Shape: (nqoi, nvars)."""
        validate_sample(self.nvars(), sample)
        return self._jacobian_batch(sample)[0]

    def _jvp(self, sample: Array, vec: Array) -> Array:
        """Jacobian of a single sample (nvars, 1) applied to ``vec``
        (nvars, 1), from the sweeps without forming the Jacobian.
        Shape: (nqoi, 1)."""
        self._refuse_without_input_jacobian()
        validate_sample(self.nvars(), sample)
        validate_sample(self.nvars(), vec)
        lefts, rights = self._sweeps(sample)
        derivatives = core_input_derivatives(self._cores, sample)
        return sweep_jvp(
            lefts, rights, input_perturbations(derivatives, vec), self._bkd
        )

    def eval_cached(self, samples: Array, cache: Dict[int, Array]) -> Array:
        """Evaluate using cached basis matrices.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)
        cache : Dict[int, Array]
            Pre-computed basis matrices from cache_basis_matrices.

        Returns
        -------
        Array
            Values at samples. Shape: (nqoi, nsamples)
        """
        return ft_eval_cached(self._cores, samples, cache, self._bkd)

    def jacobian_wrt_params_cached(
        self, samples: Array, cache: Dict[int, Array]
    ) -> Array:
        """Compute Jacobian w.r.t. params using cached basis matrices.

        Parameters
        ----------
        samples : Array
            Input samples. Shape: (nvars, nsamples)
        cache : Dict[int, Array]
            Pre-computed basis matrices from cache_basis_matrices.

        Returns
        -------
        Array
            Jacobian. Shape: (nsamples, nqoi, nparams)
        """
        return ft_jacobian_wrt_params_cached(self._cores, samples, cache, self._bkd)

    def __repr__(self) -> str:
        return (
            f"FunctionTrain(nvars={self.nvars()}, nqoi={self.nqoi()}, "
            f"nparams={self.nparams()})"
        )
