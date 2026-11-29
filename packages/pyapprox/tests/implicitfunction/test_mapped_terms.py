r"""Tests of the ``Summed`` value map.

``Summed(bkd, 3)`` maps the observation of entries ``(0, 2, 3)`` of a
4-entry state (``ObservedValue`` of ``StateEntries``) to their sum: the
value, the forward linearization (one and two columns) and the
transposed one (the weight repeated in each row) equal those of the
unsummed term summed, to 1e-12; the mapped term has one entry; a size
that is not positive, or a term of another size, is refused.
"""

import numpy as np
import pytest

from pyapprox.implicitfunction.mapped_terms import MappedStateTerm, Summed
from pyapprox.implicitfunction.observation_terms import ObservedValue, StateEntries
from pyapprox.util.backends.protocols import Array, Backend


class TestSummed:
    def test_sums_the_rows(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(3)
        term: ObservedValue[Array, Array] = ObservedValue(
            StateEntries(bkd, 4, [0, 2, 3])
        )
        summed: MappedStateTerm[Array, Array] = MappedStateTerm(term, Summed(bkd, 3))
        assert summed.nqoi() == 1
        state = bkd.asarray(rng.normal(size=(4, 1)))
        bkd.assert_allclose(
            summed.value(state),
            bkd.sum(term.value(state), axis=0, keepdims=True),
            rtol=1e-12,
        )
        inner, outer = term.derivatives().wrt_state, summed.derivatives().wrt_state
        assert inner is not None and outer is not None
        for ncols in (1, 2):
            x = bkd.asarray(rng.normal(size=(4, ncols)))
            bkd.assert_allclose(
                outer(state).apply(x),
                bkd.sum(inner(state).apply(x), axis=0, keepdims=True),
                rtol=1e-12,
            )
        weight = bkd.asarray([[0.7]])
        bkd.assert_allclose(
            outer(state).apply_transpose(weight),
            inner(state).apply_transpose(bkd.ones((3, 1)) * weight),
            rtol=1e-12,
        )

    def test_refusals(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="positive"):
            Summed(bkd, 0)
        term: ObservedValue[Array, Array] = ObservedValue(StateEntries(bkd, 4, [0, 2]))
        summed: MappedStateTerm[Array, Array] = MappedStateTerm(term, Summed(bkd, 3))
        with pytest.raises(ValueError, match="Summed of 3"):
            summed.nqoi()
