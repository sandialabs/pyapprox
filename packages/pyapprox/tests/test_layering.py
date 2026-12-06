"""The intended package graph and the files generated from it.

``pyapprox._layering`` holds each package's dependencies and distribution;
``scripts/generate_layering.py`` writes the import-linter contracts and the
convention doc's level table from it. These tests check that both
generated blocks are current, so a hand edit or an unregenerated change to
the graph fails, and that the graph's own checks reject a cycle, an
unknown package and a distribution out of order.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "generate_layering.py"


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def generator() -> ModuleType:
    return _load(SCRIPT, "generate_layering")


@pytest.fixture
def layering(generator: ModuleType) -> ModuleType:
    # A fresh copy per test, so a test may replace its tables.
    module: ModuleType = generator.load_layering()
    return module


class TestGeneratedBlocks:
    def test_blocks_are_current(self, generator: ModuleType) -> None:
        stale = [str(p.relative_to(ROOT)) for p in generator.stale_files()]
        assert stale == [], f"run scripts/generate_layering.py; stale: {stale}"

    def test_changed_graph_makes_blocks_stale(
        self,
        generator: ModuleType,
        layering: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Moving risk above probability changes both the levels contract
        # and the table.
        target = {**layering.TARGET, "risk": ("probability",)}
        monkeypatch.setattr(layering, "TARGET", target)
        stale = {p.name for p in generator.stale_files(layering)}
        assert stale == {".importlinter", "package_layering.md"}

    def test_unassigned_package_rejected(
        self,
        generator: ModuleType,
        layering: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        target = dict(layering.TARGET)
        del target["sysid"]
        monkeypatch.setattr(layering, "TARGET", target)
        with pytest.raises(ValueError, match="sysid"):
            generator.existing_packages(layering)


class TestLevels:
    def test_levels(self, layering: ModuleType) -> None:
        level = layering.levels()
        assert level["util"] == 0
        assert level["functions"] == 1
        assert level["probability"] == 2
        assert level["surrogates"] == 4
        assert level["pde"] == 5

    def test_same_level_packages_are_independent(self, layering: ModuleType) -> None:
        level = layering.levels()
        for package, deps in layering.TARGET.items():
            for dep in deps:
                assert level[dep] < level[package], f"{package} -> {dep}"

    def test_cycle_rejected(
        self, layering: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = {"util": (), "a": ("b",), "b": ("a",)}
        monkeypatch.setattr(layering, "TARGET", target)
        with pytest.raises(ValueError, match="cycle in TARGET"):
            layering.levels()

    def test_unknown_dependency_rejected(
        self, layering: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(layering, "TARGET", {"util": (), "a": ("missing",)})
        with pytest.raises(ValueError, match="missing"):
            layering.levels()


class TestDistributions:
    def test_every_package_in_one_distribution(self, layering: ModuleType) -> None:
        home = layering.distribution_of()
        assert set(home) == set(layering.TARGET)

    def test_allowed_distributions(self, layering: ModuleType) -> None:
        allowed = layering.allowed_distributions()
        assert allowed["core"] == {"core"}
        assert allowed["approximation"] == {"approximation", "core"}
        assert "probability" not in allowed["approximation"]
        assert allowed["surrogates"] == {
            "surrogates",
            "approximation",
            "probability",
            "core",
        }

    def test_package_in_two_distributions_rejected(
        self, layering: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        distributions = {
            **layering.DISTRIBUTIONS,
            "evaluation": ("evaluation", "risk"),
        }
        monkeypatch.setattr(layering, "DISTRIBUTIONS", distributions)
        with pytest.raises(ValueError, match="risk is in probability and evaluation"):
            layering.distribution_of()

    def test_distribution_importing_a_later_one_rejected(
        self, layering: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(layering, "TARGET", {**layering.TARGET, "risk": ("ode",)})
        with pytest.raises(ValueError, match="probability imports later"):
            layering.allowed_distributions()
