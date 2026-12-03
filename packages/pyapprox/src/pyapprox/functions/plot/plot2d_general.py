from typing import Any, Generic, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation, TriContourSet
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from pyapprox.functions.protocols.function import (
    FunctionProtocol,
)
from pyapprox.functions.protocols.validation import (
    validate_function,
)
from pyapprox.util.backends.protocols import Array


class Plotter2DGeneralDomain(Generic[Array]):
    """
    A specialized plotter for 2D data on general domains.

    Parameters
    ----------
    function : FunctionProtocol
        A function object implementing the FunctionProtocol interface.

    Attributes
    ----------
    _bkd : Backend[Array]
        Backend for numerical operations.
    _function : FunctionProtocol
        The function to evaluate and plot.
    """

    def __init__(self, function: FunctionProtocol[Array]):
        validate_function(function)
        if function.nvars() != 2:
            raise ValueError("Can only plot functions with nvars() == 2")
        self._bkd = function.bkd()
        self._function = function

    def plot_trisurf(
        self,
        ax: Axes3D,
        points: Array,
        qoi: int = 0,
        **kwargs: Any,
    ) -> Poly3DCollection:
        """
        Plot a 2D surface on a non-rectangular domain using trisurf.

        Parameters
        ----------
        ax : mpl_toolkits.mplot3d.Axes3D
            The axis on which to plot the surface (must use 3D projection).
        points : Array
            The scattered points in the domain, of shape (2, nsamples).
        qoi : int, optional
            The quantity of interest to plot. Defaults to 0.
        **kwargs : dict
            Additional arguments passed to the trisurf function.

        Returns
        -------
        Poly3DCollection
            The surface returned by ``Axes3D.plot_trisurf``.
        """
        if not isinstance(ax, Axes3D):
            raise ValueError("ax must use 3d projection.")

        if points.shape[0] != 2:
            raise ValueError("points must have shape (2, npoints).")

        # Evaluate the function at the scattered points
        points_np = self._bkd.to_numpy(points)
        Z = self._bkd.to_numpy(self._function(points))[qoi]

        # Create a triangulation object
        triangulation = Triangulation(points_np[0, :], points_np[1, :])

        # Plot the trisurf
        return ax.plot_trisurf(
            points_np[0, :],
            points_np[1, :],
            Z,
            triangles=triangulation.triangles,
            **kwargs,
        )

    def plot_tricontour(
        self,
        ax: Axes,
        points: Array,
        qoi: int = 0,
        **kwargs: Any,
    ) -> TriContourSet:
        """
        Plot contours on a non-rectangular domain using tricontour.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis on which to plot the contours.
        points : Array
            The scattered points in the domain, of shape (n_points, 2).
        qoi : int, optional
            The quantity of interest to plot. Defaults to 0.
        **kwargs : dict
            Additional arguments passed to the tricontour function.

        Returns
        -------
        TriContourSet
            The filled contours returned by ``Axes.tricontourf``.
        """
        if points.shape[0] != 2:
            raise ValueError("points must have shape (2, npoints).")

        # Evaluate the function at the scattered points
        points_np = self._bkd.to_numpy(points)
        Z = self._bkd.to_numpy(self._function(points))[qoi]

        # Plot the tricontour
        return ax.tricontourf(
            points_np[0, :],
            points_np[1, :],
            Z,
            **kwargs,
        )

    def __repr__(self) -> str:
        return "{0}".format(self.__class__.__name__)

    def figure(self) -> Tuple[Figure, Axes]:
        return plt.subplots(1, 1, figsize=(8, 6))

    def show(self) -> None:
        return plt.show()
