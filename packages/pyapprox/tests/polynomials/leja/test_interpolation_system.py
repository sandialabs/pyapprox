"""PivotedInterpolationSystem: an immutable weighted points-by-basis system.

Each change returns a new system and leaves the one it came from as it
was, so candidates can be tried from one system and one kept. Growing a
system (rows, columns, weights) must equal building the final system at
once with the pivots already chosen forced first.
"""

from typing import Generic, List, Tuple

import numpy as np
import pytest

from pyapprox.linalg.pivoted_lu import (
    BlockPivotRuleProtocol,
    PartialPivoting,
    RankRevealingQR,
)
from pyapprox.polynomials.leja import ChristoffelWeighting
from pyapprox.polynomials.leja.interpolation_system import (
    ColumnBlockingProtocol,
    FixedBlocking,
    PivotedInterpolationSystem,
    SingleColumnBlocking,
    TotalDegreeBlocking,
)
from pyapprox.util.backends.protocols import Array, Backend


class LegendreByDegree(Generic[Array]):
    """Products of Legendre polynomials in two variables up to total degree
    ``degree``, graded by total degree; the basis of degree d leads the
    basis of degree d + 1."""

    def __init__(self, bkd: Backend[Array], degree: int) -> None:
        self._bkd = bkd
        self._degree = degree
        self._pairs: List[Tuple[int, int]] = [
            (ii, total - ii)
            for total in range(degree + 1)
            for ii in range(total, -1, -1)
        ]

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def get_indices(self) -> Array:
        return self._bkd.asarray(
            np.array(self._pairs).T.tolist(), dtype=self._bkd.index_dtype()
        )

    def _legendre(self, x: Array) -> List[Array]:
        values = [self._bkd.ones(x.shape, dtype=x.dtype), x]
        for nn in range(1, self._degree):
            values.append(
                ((2 * nn + 1) * x * values[nn] - nn * values[nn - 1]) / (nn + 1)
            )
        return values[: self._degree + 1]

    def __call__(self, samples: Array) -> Array:
        px, py = self._legendre(samples[0]), self._legendre(samples[1])
        return self._bkd.stack([px[ii] * py[jj] for ii, jj in self._pairs], axis=1)


def uniform(nsamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, (2, nsamples))


def build_system(
    bkd: Backend[Array],
    samples: np.ndarray,
    degree: int,
    method: str = "loi",
    weighting: bool = False,
    init: List[int] | None = None,
) -> PivotedInterpolationSystem[Array]:
    """The system on Legendre products up to ``degree``: ``"loi"`` is the
    QR rule on total-degree blocks, ``"leja"`` partial pivoting without
    blocks; nothing else differs."""
    basis = LegendreByDegree(bkd, degree)
    rule: BlockPivotRuleProtocol[Array] = PartialPivoting(bkd)
    blocking: ColumnBlockingProtocol | None = None
    if method == "loi":
        rule, blocking = RankRevealingQR(bkd), TotalDegreeBlocking(basis)
    return PivotedInterpolationSystem(
        bkd,
        basis,
        bkd.asarray(samples),
        weighting=ChristoffelWeighting(bkd) if weighting else None,
        pivot_rule=rule,
        blocking=blocking,
        rtol=1e-12,
        init_pivots=None
        if init is None
        else bkd.asarray(init, dtype=bkd.index_dtype()),
    )


def pivot_list(
    bkd: Backend[Array], system: PivotedInterpolationSystem[Array]
) -> List[int]:
    return [int(ii) for ii in bkd.to_numpy(system.pivots())]


class TestPivotedInterpolationSystem:
    def test_changes_leave_the_original_unchanged(self, bkd: Backend[Array]) -> None:
        samples = uniform(60, 1)
        system = build_system(bkd, samples[:, :40], 2, weighting=True).selected(5)
        values = bkd.asarray(np.random.default_rng(2).standard_normal((1, 40)))
        pivots, coef = system.pivots(), system.coefficients(values)
        system.selected(6)
        system.with_candidates(bkd.asarray(samples[:, 40:])).selected(6)
        system.with_basis(LegendreByDegree(bkd, 3)).selected(8)
        system.with_weighting(None).selected(6)
        assert system.npivots() == 5
        bkd.assert_allclose(system.pivots(), pivots)
        bkd.assert_allclose(system.coefficients(values), coef, atol=1e-14)

    def test_try_two_candidates_keep_one(self, bkd: Backend[Array]) -> None:
        """Trying a second growth does not disturb the first."""
        system = build_system(bkd, uniform(60, 3), 2).selected(6)
        first = system.with_basis(LegendreByDegree(bkd, 3)).selected(10)
        expected = pivot_list(bkd, first)
        system.with_basis(LegendreByDegree(bkd, 4)).selected(15)
        bkd.assert_allclose(
            first.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
        )
        again = system.with_basis(LegendreByDegree(bkd, 3)).selected(10)
        bkd.assert_allclose(again.pivots(), first.pivots())

    @pytest.mark.parametrize("method, consumed", [("loi", 10), ("leja", 8)])
    def test_coefficients_interpolate_at_pivots(
        self, bkd: Backend[Array], method: str, consumed: int
    ) -> None:
        """8 pivots end inside the degree-3 block: the QR rule consumes the
        whole block (10 columns), partial pivoting 8 columns; the rest are
        zero."""
        samples = uniform(60, 4)
        basis = LegendreByDegree(bkd, 4)
        system = build_system(bkd, samples, 4, method).selected(8)
        values = bkd.asarray(np.random.default_rng(5).standard_normal((2, 60)))
        coef = system.coefficients(values)
        assert tuple(coef.shape) == (15, 2)
        pivots = system.pivots()
        bkd.assert_allclose(
            basis(bkd.asarray(samples))[pivots] @ coef, values.T[pivots], atol=1e-10
        )
        bkd.assert_allclose(coef[consumed:], bkd.zeros((15 - consumed, 2)), atol=0.0)

    def test_growth_equals_building_at_once(self, bkd: Backend[Array]) -> None:
        """Candidates and a degree added to a Christoffel-weighted system
        (weights recomputed on every row) equal the final system built at
        once with the first pivots forced."""
        samples = uniform(70, 6)
        system = build_system(bkd, samples[:, :40], 2, weighting=True).selected(5)
        first = pivot_list(bkd, system)
        grown = (
            system.with_candidates(bkd.asarray(samples[:, 40:]))
            .with_basis(LegendreByDegree(bkd, 3))
            .selected(9)
        )
        once = build_system(bkd, samples, 3, weighting=True, init=first).selected(9)
        assert grown.success() and once.success()
        bkd.assert_allclose(grown.pivots(), once.pivots())
        bkd.assert_allclose(grown.sqrt_weights(), once.sqrt_weights(), rtol=1e-12)
        values = bkd.asarray(np.random.default_rng(7).standard_normal((1, 70)))
        bkd.assert_allclose(
            grown.coefficients(values), once.coefficients(values), atol=1e-9
        )

    def test_with_nodes_equals_all_nodes_at_once(self, bkd: Backend[Array]) -> None:
        samples = uniform(14, 8)
        system = build_system(bkd, samples[:, :6], 5).selected(6)
        grown = system.with_nodes(bkd.asarray(samples[:, 6:]))
        assert system.npivots() == 6 and grown.npivots() == 14
        once = build_system(bkd, samples, 5).selected(14)
        values = bkd.asarray(np.random.default_rng(9).standard_normal((1, 14)))
        bkd.assert_allclose(
            grown.coefficients(values), once.coefficients(values), rtol=1e-8, atol=1e-9
        )

    def test_single_column_blocks_are_leja(self, bkd: Backend[Array]) -> None:
        samples = bkd.asarray(uniform(80, 10))
        basis = LegendreByDegree(bkd, 4)
        loi = PivotedInterpolationSystem(
            bkd,
            basis,
            samples,
            pivot_rule=RankRevealingQR(bkd),
            blocking=SingleColumnBlocking(),
        ).selected(15)
        leja = PivotedInterpolationSystem(
            bkd, basis, samples, pivot_rule=PartialPivoting(bkd)
        ).selected(15)
        bkd.assert_allclose(loi.pivots(), leja.pivots())

    @pytest.mark.parametrize("method", ["loi", "leja"])
    def test_quadrature_weights_integrate_the_interpolant(
        self, bkd: Backend[Array], method: str
    ) -> None:
        """For any data and moments, the weights give the integral of the
        interpolant; 8 pivots end inside a block, so this is not only the
        full-space case."""
        samples = uniform(60, 13)
        system = build_system(bkd, samples, 4, method, weighting=True).selected(8)
        rng = np.random.default_rng(14)
        moments = bkd.asarray(rng.standard_normal((15, 2)))
        values = bkd.asarray(rng.standard_normal((1, 60)))
        weights = system.quadrature_weights(moments)
        assert tuple(weights.shape) == (8, 2)
        integral = weights.T @ values.T[system.pivots()]
        bkd.assert_allclose(
            integral, moments.T @ system.coefficients(values), atol=1e-10
        )

    @pytest.mark.parametrize("method", ["loi", "leja"])
    def test_quadrature_is_exact_on_full_degrees(
        self, bkd: Backend[Array], method: str
    ) -> None:
        """10 points chosen for degree 3 in two variables integrate every
        product of Legendre polynomials of degree at most 3 under the
        uniform probability measure on [-1, 1]^2 (moments e_0)."""
        basis = LegendreByDegree(bkd, 4)
        system = build_system(bkd, uniform(80, 15), 4, method).selected(10)
        moments = bkd.asarray(np.eye(15)[:, :1])
        weights = system.quadrature_weights(moments)
        integrals = weights.T @ basis(system.pivot_samples())[:, :10]
        bkd.assert_allclose(integrals, moments[:10].T, atol=1e-12)
        bkd.assert_allclose(bkd.sum(weights), bkd.asarray(1.0), atol=1e-12)

    def test_rejects_bad_input(self, bkd: Backend[Array]) -> None:
        system = build_system(bkd, uniform(30, 11), 2).selected(4)
        with pytest.raises(ValueError, match="moments must have shape"):
            system.quadrature_weights(bkd.ones((5,)))
        with pytest.raises(ValueError, match="no pivots"):
            build_system(bkd, uniform(30, 11), 2).quadrature_weights(bkd.ones((6, 1)))
        with pytest.raises(ValueError, match="values must have shape"):
            system.coefficients(bkd.ones((1, 29)))
        with pytest.raises(ValueError, match="samples must have shape"):
            system.with_candidates(bkd.ones((3, 2)))
        with pytest.raises(ValueError, match="fewer than"):
            system.with_basis(LegendreByDegree(bkd, 1))
        with pytest.raises(ValueError, match="extend the current one"):
            system.with_basis(lambda x: 2.0 * LegendreByDegree(bkd, 3)(x))
        with pytest.raises(TypeError, match="ColumnBlockingProtocol"):
            PivotedInterpolationSystem(
                bkd,
                LegendreByDegree(bkd, 2),
                bkd.asarray(uniform(10, 12)),
                blocking=[1, 2, 3],  # type: ignore[arg-type]
            )


class IndexHolder(Generic[Array]):
    def __init__(self, bkd: Backend[Array], indices: List[List[int]]) -> None:
        self._bkd = bkd
        self._indices = indices

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def get_indices(self) -> Array:
        return self._bkd.asarray(self._indices, dtype=self._bkd.index_dtype())


class TestBlockings:
    def test_total_degree_two_variables(self, bkd: Backend[Array]) -> None:
        blocking = TotalDegreeBlocking(LegendreByDegree(bkd, 3))
        assert isinstance(blocking, ColumnBlockingProtocol)
        assert blocking.widths(10) == [1, 2, 3, 4]

    def test_total_degree_three_variables(self, bkd: Backend[Array]) -> None:
        indices = [
            [0, 1, 0, 0, 2, 1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 1, 0, 2, 1, 0],
            [0, 0, 0, 1, 0, 0, 1, 0, 1, 2],
        ]
        assert TotalDegreeBlocking(IndexHolder(bkd, indices)).widths(10) == [1, 3, 6]

    def test_total_degree_rejects_ungraded_columns(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="nondecreasing total degree"):
            TotalDegreeBlocking(IndexHolder(bkd, [[0, 2, 1], [0, 0, 0]]))
        with pytest.raises(ValueError, match="columns, not"):
            TotalDegreeBlocking(LegendreByDegree(bkd, 2)).widths(7)

    def test_fixed_and_single_column(self) -> None:
        assert FixedBlocking([1, 2, 2]).widths(5) == [1, 2, 2]
        assert SingleColumnBlocking().widths(3) == [1, 1, 1]
        with pytest.raises(ValueError, match="sum to"):
            FixedBlocking([1, 2]).widths(4)
        with pytest.raises(ValueError, match="positive"):
            FixedBlocking([1, 0])
