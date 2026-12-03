"""Tests for the parameter-sweep plots.

Each sweep is drawn as one line whose x data are the sweep's canonical
coordinates and whose y data are that sweep's slice of the values.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pyapprox.functions.sweeps.bounded import BoundedParameterSweeper
from pyapprox.functions.sweeps.plots import plot_all_sweeps, plot_single_qoi_sweep
from pyapprox.util.backends.protocols import Array, Backend

NSWEEPS = 3
NPER = 10


def _sweeper(bkd: Backend[Array]) -> BoundedParameterSweeper[Array]:
    sweeper = BoundedParameterSweeper(
        bkd.asarray([[0.0, 1.0], [-1.0, 2.0]]), nsamples_per_sweep=NPER, bkd=bkd
    )
    sweeper.rvs(nsweeps=NSWEEPS)
    return sweeper


class TestSweepPlots:
    def test_all_sweeps_draw_one_line_each(self, bkd: Backend[Array]) -> None:
        sweeper = _sweeper(bkd)
        values = bkd.arange(NSWEEPS * NPER) * 1.0
        fig, ax = plt.subplots()
        plot_all_sweeps(sweeper, values, ax, bkd, color="k")
        lines = ax.get_lines()
        assert [line.get_label() for line in lines] == [
            f"Sweep {ii}" for ii in range(NSWEEPS)
        ]
        canonical = sweeper.canonical_active_samples()
        for ii, line in enumerate(lines):
            bkd.assert_allclose(
                bkd.asarray(np.asarray(line.get_xdata())), canonical[ii, :], rtol=1e-12
            )
            bkd.assert_allclose(
                bkd.asarray(np.asarray(line.get_ydata())),
                values[ii * NPER : (ii + 1) * NPER],
                rtol=1e-12,
            )
            assert line.get_color() == "k"
        plt.close(fig)

    def test_custom_labels(self, bkd: Backend[Array]) -> None:
        sweeper = _sweeper(bkd)
        fig, ax = plt.subplots()
        names = ["a", "b", "c"]
        plot_all_sweeps(sweeper, bkd.zeros((NSWEEPS * NPER,)), ax, bkd, labels=names)
        assert [line.get_label() for line in ax.get_lines()] == names
        plt.close(fig)

    def test_rejects_wrong_value_shape(self, bkd: Backend[Array]) -> None:
        sweeper = _sweeper(bkd)
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="wrong shape"):
            plot_single_qoi_sweep(sweeper, bkd.zeros((NPER,)), 0, ax, bkd)
        plt.close(fig)

    def test_rejects_sweep_id_out_of_range(self, bkd: Backend[Array]) -> None:
        sweeper = _sweeper(bkd)
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="out of range"):
            plot_single_qoi_sweep(
                sweeper, bkd.zeros((NSWEEPS * NPER,)), NSWEEPS, ax, bkd
            )
        plt.close(fig)
