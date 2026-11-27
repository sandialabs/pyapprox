"""Tests for the eigenpair convention every eigensolver returns."""

import pytest

from pyapprox.linalg.lowrank.eigenpairs import finalize_eigenpairs
from pyapprox.util.backends.protocols import Array, Backend


class TestFinalizeEigenpairs:
    """The postcondition, tested without going through a solver.

    Free-standing so it can be used by a Nystrom expansion, which does
    not fit the solve skeleton, and by external solvers implementing the
    protocol directly.
    """

    def test_clips_negative_eigenvalues(self, bkd: Backend[Array]) -> None:
        """A covariance is PSD, so negatives are rounding on true zeros.

        Left unclipped they become NaN when a KLE takes their square
        root to scale the basis, and the NaN reaches every field
        evaluation. Clipping keeps the NaN out, but only where the
        negative really is rounding: a term at -1e-16 relative is
        indistinguishable from a zero the caller should not have
        requested, so it is clipped *and* rejected rather than
        returned as a zero-variance mode.
        """
        vals = bkd.array([2.0, 1.0, -1e-16])
        vecs = bkd.eye(3)
        with pytest.raises(ValueError, match="rather than variance"):
            finalize_eigenpairs(vals, vecs, None, 3, bkd)
        # Truncating past the negligible term leaves a valid basis, so
        # the rejection is about the requested count, not the operator.
        out_vals, _ = finalize_eigenpairs(vals, vecs, None, 2, bkd)
        assert float(bkd.to_numpy(out_vals).min()) > 0.0

    def test_rejects_indefinite_kernel(self, bkd: Backend[Array]) -> None:
        """A negative far past rounding is not a zero to be clipped.

        Clipping it would report a mode carrying no variance for an
        operator that is not a covariance at all. It raises under the
        same message as over-requesting: both mean the retained terms
        outran what the operator supplies.
        """
        vals = bkd.array([2.0, 1.0, -1e-2])
        vecs = bkd.eye(3)
        with pytest.raises(ValueError, match="rather than variance"):
            finalize_eigenpairs(vals, vecs, None, 3, bkd)

    def test_sorts_descending(self, bkd: Backend[Array]) -> None:
        vals = bkd.array([0.5, 3.0, 1.0])
        vecs = bkd.eye(3)
        out_vals, _ = finalize_eigenpairs(vals, vecs, None, 3, bkd)
        bkd.assert_allclose(out_vals, bkd.array([3.0, 1.0, 0.5]), rtol=1e-14)

    def test_truncates_to_nterms(self, bkd: Backend[Array]) -> None:
        vals = bkd.array([0.5, 3.0, 1.0])
        vecs = bkd.eye(3)
        out_vals, out_vecs = finalize_eigenpairs(vals, vecs, None, 2, bkd)
        assert out_vals.shape[0] == 2
        assert out_vecs.shape[1] == 2

    def test_undoes_the_weighting(self, bkd: Backend[Array]) -> None:
        """Dividing by sqrt(w) is what returns the unweighted basis."""
        vals = bkd.array([2.0, 1.0])
        vecs = bkd.eye(2)
        sqrt_w = bkd.array([2.0, 4.0])
        _, out_vecs = finalize_eigenpairs(vals, vecs, sqrt_w, 2, bkd)
        expected = bkd.eye(2) / sqrt_w[:, None]
        # signs are fixed afterwards, so compare magnitudes
        bkd.assert_allclose(bkd.abs(out_vecs), bkd.abs(expected), rtol=1e-14)
