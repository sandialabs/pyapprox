"""The experimental ``JaxBkd``: every row of the conformance table in
``tests/_helpers/backend_conformance.py`` of a method it implements (one
not in ``NOT_YET_ON_JAX``), run eagerly, as the general ``bkd`` fixture
will once ``JaxBkd`` joins it; compiled rows run in
``test_backend_conformance.py``. Also what ``JaxBkd.jit`` does beyond
the other backends: ``static_argnames`` and its cache across pickling.

JAX is optional, so the whole module is skipped without it.
"""

import pickle
from typing import Callable

import pytest

# Skip the module without jax; the imports below are then ordinary ones.
pytest.importorskip("jax")

import jax
import jax.numpy as jnp
import numpy as np
import scipy.special
from numpy.typing import NDArray

from pyapprox.util.backends.jax import JaxBkd
from pyapprox.util.backends.precision import Precision
from tests._helpers.backend_conformance import (
    CASES,
    NOT_YET_ON_JAX,
    TAIL_CASES,
    Case,
    TailCase,
    case_id,
    check_tail,
    run_case,
)

_ON_JAX = [case for case in CASES if case.method not in NOT_YET_ON_JAX]

# Annotated alias: jax.config.update is untyped in jax's stubs.
_update_config: Callable[[str, bool], None] = jax.config.update


@pytest.fixture
def jax_bkd() -> JaxBkd:
    # 64-bit types are the caller's to enable; JaxBkd only checks them.
    _update_config("jax_enable_x64", True)
    return JaxBkd()


@pytest.mark.parametrize("case", _ON_JAX, ids=case_id)
def test_conforms_on_jax(jax_bkd: JaxBkd, case: Case) -> None:
    run_case(jax_bkd, case)


def test_stop_gradient_drops_the_derivative(jax_bkd: JaxBkd) -> None:
    """x + stop_gradient(x)^2 has Jacobian I (JaxBkd has no jacobian
    yet, so jax's own is used)."""
    point = jnp.asarray([0.5, -1.5, 2.0])

    def function(x: jax.Array) -> jax.Array:
        return x + jax_bkd.stop_gradient(x) ** 2

    jax_bkd.assert_allclose(jax.jacfwd(function)(point), jnp.eye(3))


def _not_elementwise(array: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.sum(array))


def _quantile(shape: jax.Array, probs: jax.Array) -> jax.Array:
    return JaxBkd().host_call(scipy.special.gammaincinv, shape, probs)


class TestHostCallOnJax:
    """host_call under JAX's transforms: the callback is traced, not a
    host round trip at trace time."""

    def test_jit(self, jax_bkd: JaxBkd) -> None:
        shape = jnp.asarray([[0.5], [3.0]])
        probs = jnp.asarray([0.1, 0.5, 0.9])
        expected = scipy.special.gammaincinv([[0.5], [3.0]], [0.1, 0.5, 0.9])
        jax_bkd.assert_allclose(
            jax.jit(_quantile)(shape, probs), jnp.asarray(expected), rtol=1e-15
        )

    def test_grad_and_jacrev_see_a_constant(self, jax_bkd: JaxBkd) -> None:
        shape = jnp.asarray([2.0, 2.0])
        probs = jnp.asarray([0.2, 0.7])

        def total(p: jax.Array) -> jax.Array:
            return jnp.sum(p + _quantile(shape, p))

        jax_bkd.assert_allclose(jax.grad(total)(probs), jnp.ones(2))
        jax_bkd.assert_allclose(
            jax.jacrev(lambda p: p + _quantile(shape, p))(probs), jnp.eye(2)
        )

    def test_vmap(self, jax_bkd: JaxBkd) -> None:
        shapes = jnp.asarray([0.3, 1.0, 40.0])
        probs = jnp.asarray([0.01, 0.5, 0.99])
        batched = jax.vmap(_quantile, in_axes=(0, None))(shapes, probs)
        expected = scipy.special.gammaincinv(
            np.asarray([0.3, 1.0, 40.0])[:, None], [0.01, 0.5, 0.99]
        )
        assert batched.shape == (3, 3)
        jax_bkd.assert_allclose(batched, jnp.asarray(expected), rtol=1e-15)

    def test_not_elementwise_fails_when_run(self, jax_bkd: JaxBkd) -> None:
        # The callback's ValueError surfaces as JAX's runtime error.
        with pytest.raises(jax.errors.JaxRuntimeError, match="elementwise"):
            jax_bkd.host_call(_not_elementwise, jnp.asarray([[1.0, 2.0]]))


@pytest.mark.parametrize("case", TAIL_CASES, ids=lambda case: case.method)
def test_tail_matches_scipy_on_jax(jax_bkd: JaxBkd, case: TailCase) -> None:
    """The cases of ``test_special_function_tails.py``: no absolute
    tolerance, so a tail rounded to zero fails."""
    check_tail(jax_bkd, case)


def _ones_sum(scale: jax.Array, *, bkd: JaxBkd, size: int) -> jax.Array:
    # size sets a shape, so it must be static under jax.jit.
    return bkd.sum(bkd.ones((size,)) * scale)


class TestJaxJit:
    def test_static_argnames_select_a_shape(self, jax_bkd: JaxBkd) -> None:
        compiled = jax_bkd.jit(_ones_sum, static_argnames=("size",))
        scale = jax_bkd.asarray(2.0)
        jax_bkd.assert_allclose(compiled(scale, size=3), jax_bkd.asarray(6.0))
        jax_bkd.assert_allclose(compiled(scale, size=5), jax_bkd.asarray(10.0))

    def test_a_shape_argument_must_be_static(self, jax_bkd: JaxBkd) -> None:
        compiled = jax_bkd.jit(_ones_sum)
        with pytest.raises(TypeError):
            compiled(jax_bkd.asarray(2.0), size=3)

    def test_cached_per_kernel_and_options(self, jax_bkd: JaxBkd) -> None:
        first = jax_bkd.jit(_ones_sum, static_argnames=("size",))
        assert jax_bkd.jit(_ones_sum, static_argnames=("size",)) is first
        assert (
            jax_bkd.jit(_ones_sum, static_argnames=("size",), dynamic=True) is not first
        )

    def test_pickles_without_its_cache(self, jax_bkd: JaxBkd) -> None:
        jax_bkd.jit(_ones_sum, static_argnames=("size",))
        restored = pickle.loads(pickle.dumps(jax_bkd))
        compiled = restored.jit(_ones_sum, static_argnames=("size",))
        restored.assert_allclose(
            compiled(restored.asarray(1.5), size=2), restored.asarray(3.0)
        )


class TestConfiguration:
    """What JAX's process-wide 64-bit switch adds; the configurations
    themselves run through config_bkd in the other backend tests."""

    def test_double_needs_64_bit_types(self) -> None:
        with jax.enable_x64(False):
            with pytest.raises(ValueError, match="jax_enable_x64"):
                JaxBkd(precision=Precision.DOUBLE)

    def test_single_runs_without_64_bit_types(self) -> None:
        with jax.enable_x64(False):
            bkd = JaxBkd(precision=Precision.SINGLE)
            assert bkd.zeros((2,)).dtype == jnp.float32
            assert bkd.arange(3).dtype == bkd.index_dtype() == jnp.int32
            assert bkd.asarray([0.1]).dtype == jnp.float32

    def test_construction_leaves_the_switch_alone(self) -> None:
        with jax.enable_x64(False):
            JaxBkd(precision=Precision.SINGLE)
            assert not jax.config.jax_enable_x64

    def test_precision_change_keeps_the_trace(self, jax_bkd: JaxBkd) -> None:
        single = jax_bkd.replace(precision=Precision.SINGLE)

        def through_single(x: jax.Array) -> jax.Array:
            narrowed = single.from_other(x, jax_bkd)
            return jax_bkd.sum(jax_bkd.from_other(narrowed * 2.0, single))

        gradient = jax.grad(through_single)(jax_bkd.asarray([1.0, 2.0, 3.0]))
        jax_bkd.assert_allclose(gradient, 2.0 * jax_bkd.ones((3,)))
