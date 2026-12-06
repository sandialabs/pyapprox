"""The test-level ratchet: test files importing a package above their
own or on its level are counted per package and held at the baselines in
ratchet_baselines.txt."""

from pathlib import Path

import pytest

import pyapprox
from pyapprox._moved_ratchet import BASELINE_FILE
from pyapprox._test_level_ratchet import (
    LEVEL,
    allowed,
    check,
    helper_packages,
    package_of,
    scan,
)


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


_TESTS = "packages/pyapprox/tests"


def test_allowed_is_the_dependency_closure() -> None:
    # probability -> functions, linalg; nothing above or beside it.
    assert allowed("probability") == {"probability", "functions", "linalg", "util"}
    # ode reaches linalg directly and through implicitfunction.
    assert allowed("ode") == {"ode", "implicitfunction", "functions", "linalg", "util"}


def test_package_of_resolves_old_paths_and_locations() -> None:
    assert package_of("pyapprox.surrogates.affine.basis") == "surrogates"
    # An old path counts at its new package, through a move of a move.
    old_kernels = "pyapprox.surrogates.kernels.matern"  # moved: allow
    old_kle = "pyapprox.surrogates.kle.truncation"  # moved: allow
    assert package_of(old_kernels) == "kernels"
    assert package_of(old_kle) == "linalg"
    # A package living inside another counts as itself.
    assert package_of("pyapprox.pde.coupling.graph") == "coupling"
    assert package_of("pyapprox.pde.galerkin") == "pde"
    assert package_of("pyapprox") is None
    assert package_of("numpy.linalg") is None


def test_scan_classifies_upward_peer_and_lower_imports(tmp_path: Path) -> None:
    _write(
        tmp_path,
        f"{_TESTS}/probability/test_lower.py",
        "from pyapprox.functions.derivatives import Derivatives\n"
        "from pyapprox.linalg.operators import Op\n"
        "from pyapprox.util.backends.protocols import Backend\n"
        "import numpy as np\n",
    )
    _write(
        tmp_path,
        f"{_TESTS}/probability/test_upward.py",
        "from pyapprox.surrogates.affine.basis import Basis\n",
    )
    # risk is below probability but not among its dependencies: forbidden.
    _write(
        tmp_path,
        f"{_TESTS}/probability/sub/test_peer.py",
        "from pyapprox.risk import AVaR\n",
    )
    # A function-level import counts.
    _write(
        tmp_path,
        f"{_TESTS}/polynomials/test_lazy.py",
        "def test_f():\n    from pyapprox.probability import Gaussian\n",
    )
    # An old path counts at its new package: kernels is above polynomials'
    # reach.
    _write(
        tmp_path,
        f"{_TESTS}/polynomials/test_old_path.py",
        "import pyapprox.surrogates.kernels.matern\n",  # moved: allow
    )
    _write(
        tmp_path,
        f"{_TESTS}/pde/coupling/test_reaches_pde.py",
        "from pyapprox.pde import galerkin\n",
    )
    # Files directly under tests/ and in _ directories are not scanned.
    _write(tmp_path, f"{_TESTS}/test_repo.py", "import pyapprox.sysid\n")
    _write(tmp_path, f"{_TESTS}/_scripts/s.py", "import pyapprox.sysid\n")
    found, unassigned = scan(tmp_path)
    assert unassigned == []
    assert found == {
        "probability": [
            f"{_TESTS}/probability/sub/test_peer.py: risk",
            f"{_TESTS}/probability/test_upward.py: surrogates",
        ],
        "polynomials": [
            f"{_TESTS}/polynomials/test_lazy.py: probability",
            f"{_TESTS}/polynomials/test_old_path.py: kernels",
        ],
        "coupling": [f"{_TESTS}/pde/coupling/test_reaches_pde.py: pde"],
    }


def test_helpers_count_as_every_package_they_reach(tmp_path: Path) -> None:
    _write(tmp_path, "tests/_helpers/__init__.py", "")
    _write(
        tmp_path,
        "tests/_helpers/deep.py",
        "from pyapprox.surrogates.gaussianprocess import GP\n",
    )
    _write(tmp_path, "tests/_helpers/middle.py", "from tests._helpers import deep\n")
    _write(
        tmp_path,
        "tests/_helpers/sub/top.py",
        "from tests._helpers.middle import thing\nimport pyapprox.linalg\n",
    )
    helpers = helper_packages(tmp_path)
    assert helpers["tests._helpers.sub.top"] == {"surrogates", "linalg"}
    assert helpers["tests._helpers.deep"] == {"surrogates"}
    # A test reaching surrogates only through a two-deep chain is counted.
    _write(
        tmp_path,
        f"{_TESTS}/probability/test_helper.py",
        "from tests._helpers.sub.top import make\n",
    )
    found, _ = scan(tmp_path)
    assert found == {
        "probability": [f"{_TESTS}/probability/test_helper.py: surrogates"]
    }


def test_unassigned_test_directory_fails(tmp_path: Path) -> None:
    _write(tmp_path, f"{_TESTS}/nowhere/test_a.py", "import numpy\n")
    _write(tmp_path, BASELINE_FILE, "")
    problems, _ = check(tmp_path)
    assert problems == [
        f"{_TESTS}/nowhere/test_a.py is in a test directory naming no TARGET package"
    ]


def test_ratchet_holds_counts_at_their_baselines(tmp_path: Path) -> None:
    _write(
        tmp_path,
        f"{_TESTS}/probability/test_up.py",
        "import pyapprox.surrogates\n",
    )
    _write(tmp_path, f"{_TESTS}/risk/test_ok.py", "import pyapprox.risk\n")
    _write(
        tmp_path,
        BASELINE_FILE,
        "test-level:probability=0\ntest-level:risk=1\ntest-level:gone=0\n",
    )
    problems, notices = check(tmp_path)
    assert problems == [
        "probability: 1 test files import a package above it or on its "
        "level, baseline 0; move each to the package it needs or to "
        "tests/integration/, or test against a stand-in at this level:\n"
        f"  {_TESTS}/probability/test_up.py: surrogates",
        f"{LEVEL.key}gone is stale: gone is not checked",
    ]
    # A count below its baseline does not fail; it is a notice to lower it.
    assert notices == ["risk: down to 0; set test-level:risk=0"]
    _write(tmp_path, BASELINE_FILE, "test-level:probability=1\n")
    problems, _ = check(tmp_path)
    assert problems == ["no baseline for risk: add test-level:risk=0"]


def test_repository_holds_its_baselines() -> None:
    # src/pyapprox/__init__.py -> the repository root holding the baselines.
    root = Path(pyapprox.__file__).resolve().parents[4]
    if not (root / BASELINE_FILE).exists():
        pytest.skip("not a source checkout")
    problems, _ = check(root)
    assert problems == []
