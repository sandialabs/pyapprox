"""assemble_full_samples: rows placed by index, refusals, and a gradient
that reaches the design sample."""

import pytest

from pyapprox.riskopt.full_samples import assemble_full_samples
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


class TestAssembleFullSamples:
    def test_rows_by_index(self, bkd: Backend[Array]) -> None:
        # Design variables at rows 0 and 2, the random one at row 1.
        design = bkd.asarray([[1.5], [-2.0]])
        quad = bkd.asarray([[0.1, 0.2, 0.3]])
        full = assemble_full_samples(design, quad, [0, 2], [1], 3, bkd)
        expected = bkd.asarray([[1.5, 1.5, 1.5], [0.1, 0.2, 0.3], [-2.0, -2.0, -2.0]])
        bkd.assert_allclose(full, expected, rtol=1e-15)

    def test_refuses_indices_not_covering_every_row(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        design = bkd.asarray([[1.0]])
        quad = bkd.asarray([[0.1, 0.2]])
        with pytest.raises(ValueError, match="exactly once"):
            assemble_full_samples(design, quad, [0], [2], 3, bkd)
        with pytest.raises(ValueError, match="exactly once"):
            assemble_full_samples(design, quad, [0], [0], 2, bkd)

    def test_gradient_reaches_the_design_sample(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d/d(design) of sum over quadrature points of each row: every
        design row is repeated n_quad = 3 times, so its derivative is 3
        in its own row and 0 elsewhere; the random row does not depend on
        the design."""
        bkd = autodiff_bkd
        quad = bkd.asarray([[0.1, 0.2, 0.3]])

        def row_sums(flat: Array) -> Array:
            full = assemble_full_samples(
                bkd.reshape(flat, (2, 1)), quad, [0, 2], [1], 3, bkd
            )
            return bkd.sum(full, axis=1)

        jac = bkd.jacobian(row_sums, bkd.asarray([1.5, -2.0]))
        expected = bkd.asarray([[3.0, 0.0], [0.0, 0.0], [0.0, 3.0]])
        bkd.assert_allclose(jac, expected, rtol=1e-15)
