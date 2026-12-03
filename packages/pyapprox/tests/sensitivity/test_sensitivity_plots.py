"""Tests for the sensitivity-index plots.

Each plot is checked through what matplotlib drew: the wedge sizes and
labels of a pie, the bar heights of a bar chart.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.container import BarContainer
from matplotlib.patches import Wedge

from pyapprox.sensitivity.plots import (
    plot_interaction_values,
    plot_main_effects,
    plot_total_effects,
)
from pyapprox.util.backends.protocols import Array, Backend


def _wedge_fractions(wedges: list[Wedge]) -> list[float]:
    """Angular fraction of the full circle covered by each wedge.

    Matplotlib stores the angles in single precision, so comparisons use a
    single-precision tolerance.
    """
    return [float(w.theta2 - w.theta1) / 360.0 for w in wedges]


class TestPlotMainEffects:
    def test_all_variables_fit(self, bkd: Backend[Array]) -> None:
        # Every variable fits under the truncation and slice limits, so all
        # three get a wedge, largest first.
        fig, ax = plt.subplots()
        artists = plot_main_effects(bkd.asarray([0.1, 0.5, 0.3]), ax, bkd, rv="x")
        wedges, labels = artists[0], artists[1]
        assert [t.get_text() for t in labels] == ["$x_{2}$", "$x_{3}$", "$x_{1}$"]
        bkd.assert_allclose(
            bkd.asarray(_wedge_fractions(wedges)),
            bkd.asarray([0.5, 0.3, 0.1]) / 0.9,
            rtol=1e-6,
        )
        plt.close(fig)

    def test_remainder_grouped_as_other(self, bkd: Backend[Array]) -> None:
        # max_slices=2 keeps z_1 and z_2; the remaining 0.6 becomes "other".
        fig, ax = plt.subplots()
        effects = bkd.asarray([0.2, 0.15, 0.14, 0.13, 0.12, 0.11, 0.1])
        artists = plot_main_effects(effects, ax, bkd, max_slices=2)
        labels = [t.get_text() for t in artists[1]]
        assert labels == ["$z_{1}$", "$z_{2}$", r"$\mathrm{other}$"]
        bkd.assert_allclose(
            bkd.asarray(_wedge_fractions(artists[0])),
            bkd.asarray([0.2, 0.15, 0.6]) / 0.95,
            rtol=1e-6,
        )
        plt.close(fig)

    def test_selects_qoi_column(self, bkd: Backend[Array]) -> None:
        fig, ax = plt.subplots()
        effects = bkd.asarray([[0.9, 0.1], [0.05, 0.6]])
        artists = plot_main_effects(effects, ax, bkd, qoi=1)
        assert [t.get_text() for t in artists[1]] == ["$z_{2}$", "$z_{1}$"]
        plt.close(fig)

    def test_rejects_sum_above_one(self, bkd: Backend[Array]) -> None:
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="greater than 1"):
            plot_main_effects(bkd.asarray([0.7, 0.6]), ax, bkd)
        plt.close(fig)


class TestPlotTotalEffects:
    def test_bar_heights_and_labels(self, bkd: Backend[Array]) -> None:
        fig, ax = plt.subplots()
        total = bkd.asarray([[0.7], [0.4], [0.05]])
        bars = plot_total_effects(total, ax, bkd, rv="x")
        assert isinstance(bars, BarContainer)
        bkd.assert_allclose(
            bkd.asarray([b.get_height() for b in bars]),
            bkd.asarray([0.7, 0.4, 0.05]),
            rtol=1e-12,
        )
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["$x_{1}$", "$x_{2}$", "$x_{3}$"]
        plt.close(fig)


class TestPlotInteractionValues:
    def test_interaction_label_and_sizes(self, bkd: Backend[Array]) -> None:
        fig, ax = plt.subplots()
        values = bkd.asarray([0.5, 0.3, 0.15])
        terms = bkd.asarray(np.array([[1, 0, 1], [0, 1, 1]]))
        artists = plot_interaction_values(values, terms, ax, bkd)
        labels = [t.get_text() for t in artists[1]]
        assert labels == ["$z_{1}$", "$z_{2}$", "$(z_{1},z_{2})$"]
        bkd.assert_allclose(
            bkd.asarray(_wedge_fractions(artists[0])),
            bkd.asarray([0.5, 0.3, 0.15]) / 0.95,
            rtol=1e-6,
        )
        plt.close(fig)
