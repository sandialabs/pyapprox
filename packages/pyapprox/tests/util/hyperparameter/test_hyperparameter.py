from typing import Callable, List

import pytest

from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter.hyperparameter import HyperParameter


class TestHyperParameter:
    """
    Base test class for HyperParameter.

    Derived classes must implement the bkd() method to provide the backend.
    """

    def _make_params(self, bkd):
        """Set up the test data for HyperParameter."""
        name = "example_param"
        nparams = 3
        values = bkd.array([1.0, 2.0, 3.0])
        bounds = bkd.array([[0.1, 10.0], [0.1, 10.0], [0.1, 10.0]])
        return name, nparams, values, bounds

    def test_initialization(self, bkd) -> None:
        """
        Test the initialization of HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        assert hyperparameter.nparams() == nparams
        bkd.assert_allclose(hyperparameter.get_values(), values)
        bkd.assert_allclose(hyperparameter.get_bounds(), bounds)

    def test_get_values(self, bkd) -> None:
        """
        Test the get_values function of HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        bkd.assert_allclose(hyperparameter.get_values(), values)

    def test_get_bounds(self, bkd) -> None:
        """
        Test retrieving the bounds for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        bkd.assert_allclose(hyperparameter.get_bounds(), bounds)

    def test_active_indices(self, bkd) -> None:
        """
        Test setting and getting active indices for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        active_indices = bkd.array([0, 2])
        hyperparameter.set_active_indices(active_indices)
        bkd.assert_allclose(hyperparameter.get_active_indices(), active_indices)

    def test_set_all_active(self, bkd) -> None:
        """
        Test setting all parameters to active for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        hyperparameter.set_all_active()
        bkd.assert_allclose(
            hyperparameter.get_active_indices(),
            bkd.arange(nparams, dtype=int),
        )

    def test_set_all_inactive(self, bkd) -> None:
        """
        Test setting all parameters to inactive for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        hyperparameter.set_all_inactive()
        assert hyperparameter.get_active_indices().shape[0] == 0

    def test_get_active_values(self, bkd) -> None:
        """
        Test retrieving active values for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        active_indices = bkd.array([0, 2])
        hyperparameter.set_active_indices(active_indices)
        bkd.assert_allclose(
            hyperparameter.get_active_values(),
            bkd.array([1.0, 3.0]),
        )

    def test_set_active_values(self, bkd) -> None:
        """
        Test setting active values for HyperParameter.
        """
        name, nparams, values, bounds = self._make_params(bkd)
        hyperparameter = HyperParameter(
            name=name,
            nparams=nparams,
            values=values,
            bounds=bounds,
            bkd=bkd,
        )
        active_indices = bkd.array([0, 2])
        hyperparameter.set_active_indices(active_indices)
        new_active_values = bkd.array([7.0, 8.0])
        hyperparameter.set_active_values(new_active_values)
        bkd.assert_allclose(
            hyperparameter.get_active_values(),
            new_active_values,
        )


def _leaf(bkd: Backend[Array], active: List[int]) -> HyperParameter[Array]:
    hyp = HyperParameter("theta", 3, bkd.asarray([1.0, 2.0, 3.0]), (-10.0, 10.0), bkd)
    hyp.set_active_indices(bkd.asarray(active, dtype=bkd.index_dtype()))
    return hyp


def _setter_loss(hyp: HyperParameter[Array]) -> Callable[[Array], Array]:
    """sum(values**2) evaluated through set_active_values, as a loss does."""

    def loss(active: Array) -> Array:
        hyp.set_active_values(active)
        values = hyp.get_values()
        return hyp.bkd().reshape(hyp.bkd().sum(values * values), (1,))

    return loss


class TestFunctionalSetters:
    def test_caller_array_unchanged_after_set_values(self, bkd: Backend[Array]) -> None:
        hyp = _leaf(bkd, [0, 1, 2])
        given = bkd.asarray([4.0, 5.0, 6.0])
        hyp.set_values(given)
        hyp.set_active_values(bkd.asarray([7.0, 8.0, 9.0]))
        bkd.assert_allclose(given, bkd.asarray([4.0, 5.0, 6.0]))

    def test_caller_array_unchanged_after_construction(
        self, bkd: Backend[Array]
    ) -> None:
        given = bkd.asarray([4.0, 5.0, 6.0])
        hyp = HyperParameter("theta", 3, given, (-10.0, 10.0), bkd)
        hyp.set_active_values(bkd.asarray([7.0, 8.0, 9.0]))
        bkd.assert_allclose(given, bkd.asarray([4.0, 5.0, 6.0]))

    def test_partly_active_keeps_fixed_entries(self, bkd: Backend[Array]) -> None:
        hyp = _leaf(bkd, [0, 2])
        hyp.set_active_values(bkd.asarray([7.0, 9.0]))
        bkd.assert_allclose(hyp.get_values(), bkd.asarray([7.0, 2.0, 9.0]))

    def test_entry_turned_fixed_keeps_its_last_active_value(
        self, bkd: Backend[Array]
    ) -> None:
        hyp = _leaf(bkd, [0, 1, 2])
        hyp.set_active_values(bkd.asarray([7.0, 8.0, 9.0]))
        hyp.set_active_indices(bkd.asarray([1], dtype=bkd.index_dtype()))
        hyp.set_active_values(bkd.asarray([5.0]))
        bkd.assert_allclose(hyp.get_values(), bkd.asarray([7.0, 5.0, 9.0]))

    def test_fully_fixed_is_unchanged(self, bkd: Backend[Array]) -> None:
        hyp = _leaf(bkd, [])
        hyp.set_active_values(bkd.zeros((0,)))
        bkd.assert_allclose(hyp.get_values(), bkd.asarray([1.0, 2.0, 3.0]))

    def test_out_of_range_and_negative_indices_raise(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        hyp = _leaf(bkd, [0])
        with pytest.raises(ValueError, match="exceed nparams"):
            hyp.set_active_indices(bkd.asarray([0, 3], dtype=bkd.index_dtype()))
        with pytest.raises(ValueError, match=">= 0"):
            hyp.set_active_indices(bkd.asarray([-1], dtype=bkd.index_dtype()))

    @pytest.mark.parametrize("active", [[0, 1, 2], [0, 2]])
    def test_repeated_jacobians_give_the_analytic_gradient(
        self, autodiff_bkd: AutodiffBackend[Array], active: List[int]
    ) -> None:
        """d/da sum(values**2) = 2a for the active entries, the same on
        every call through the setter (no stale graph is reused)."""
        bkd = autodiff_bkd
        hyp = _leaf(bkd, active)
        loss = _setter_loss(hyp)
        for scale in (1.0, 2.0, 3.0):
            point = bkd.asarray([scale * (i + 1.0) for i in range(len(active))])
            bkd.assert_allclose(
                bkd.jacobian(loss, point), bkd.reshape(2.0 * point, (1, -1))
            )

    def test_fully_active_leaf_keeps_no_graph_after_a_plain_set(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """After an autograd evaluation, setting plain values leaves the
        leaf untracked: the fitted parameters hold no stale graph."""
        bkd = autodiff_bkd
        hyp = _leaf(bkd, [0, 1, 2])
        bkd.jacobian(_setter_loss(hyp), bkd.asarray([1.0, 2.0, 3.0]))
        hyp.set_active_values(bkd.asarray([4.0, 5.0, 6.0]))
        assert not bkd.tracks_gradient(hyp.get_values())

    def test_partly_active_leaf_keeps_no_graph_after_a_plain_set(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        hyp = _leaf(bkd, [0, 2])
        bkd.jacobian(_setter_loss(hyp), bkd.asarray([1.0, 3.0]))
        hyp.set_active_values(bkd.asarray([4.0, 6.0]))
        assert not bkd.tracks_gradient(hyp.get_values())
