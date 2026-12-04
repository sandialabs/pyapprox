"""What ``TorchBkd.host_call`` adds: its custom operator compiles with
``fullgraph=True`` (no graph break), is batched under
``torch.func.vmap``, gives zero derivatives under ``torch.func.jacrev``,
and is defined once per host function.

Torch is optional, so the whole module is skipped without it.
"""

import numpy as np
import pytest
import scipy.special

# Skip the module without torch; the imports below are then ordinary ones.
pytest.importorskip("torch")

import torch

from pyapprox.util.backends.torch import _HOST_OPS, TorchBkd


def _quantile_plus_x(x: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    bkd = TorchBkd()
    return x + bkd.host_call(scipy.special.gammaincinv, shape, x)


class TestTorchHostCall:
    def test_compiles_fullgraph(self, torch_bkd: TorchBkd) -> None:
        # A graph break raises under fullgraph=True.
        torch._dynamo.reset()
        bkd = torch_bkd
        x = bkd.asarray([0.1, 0.5, 0.9])
        shape = bkd.asarray([[0.5], [3.0]])
        compiled = torch.compile(_quantile_plus_x, fullgraph=True)
        expected = x + bkd.asarray(
            scipy.special.gammaincinv([[0.5], [3.0]], [0.1, 0.5, 0.9])
        )
        bkd.assert_allclose(compiled(x, shape), expected, rtol=1e-15)

    def test_vmap_broadcasts_batched_and_unbatched_arguments(
        self, torch_bkd: TorchBkd
    ) -> None:
        """Shapes (1, 4) mapped over dimension 1, so each call sees (1,)
        and passes (1, 1), against unbatched probabilities (3,): the
        batch of (1, 3) results is (4, 1, 3)."""
        bkd = torch_bkd
        shapes = bkd.asarray([[0.3, 1.0, 4.0, 40.0]])
        probs = bkd.asarray([0.01, 0.5, 0.99])

        def one(shape: torch.Tensor) -> torch.Tensor:
            return bkd.host_call(scipy.special.gammaincinv, shape[:, None], probs)

        batched = torch.func.vmap(one, in_dims=1)(shapes)
        expected = scipy.special.gammaincinv(
            np.asarray([0.3, 1.0, 4.0, 40.0])[:, None, None], [0.01, 0.5, 0.99]
        )
        assert batched.shape == (4, 1, 3)
        bkd.assert_allclose(batched, bkd.asarray(expected), rtol=1e-15)

    def test_vmap_both_arguments_batched(self, torch_bkd: TorchBkd) -> None:
        bkd = torch_bkd
        shapes = bkd.asarray([0.5, 2.0, 30.0])
        probs = bkd.asarray([0.2, 0.6, 0.95])
        batched = torch.func.vmap(
            lambda k, p: bkd.host_call(scipy.special.gammaincinv, k, p)
        )(shapes, probs)
        expected = scipy.special.gammaincinv([0.5, 2.0, 30.0], [0.2, 0.6, 0.95])
        bkd.assert_allclose(batched, bkd.asarray(expected), rtol=1e-15)

    def test_jacrev_sees_a_constant(self, torch_bkd: TorchBkd) -> None:
        bkd = torch_bkd
        x = bkd.asarray([0.2, 0.7])

        def function(p: torch.Tensor) -> torch.Tensor:
            return p + bkd.host_call(scipy.special.ndtri, p)

        bkd.assert_allclose(torch.func.jacrev(function)(x), bkd.eye(2))

    def test_one_operator_per_function(self, torch_bkd: TorchBkd) -> None:
        bkd = torch_bkd
        x = bkd.asarray([0.25])
        bkd.host_call(np.cos, x)
        count = len(_HOST_OPS)
        bkd.host_call(np.cos, x)
        bkd.host_call(np.cos, bkd.asarray([[0.5, 0.75]]))
        assert len(_HOST_OPS) == count
