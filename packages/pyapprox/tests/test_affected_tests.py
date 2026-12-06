"""Selecting the tests a change can affect (``scripts/affected_tests.py``).

Each case builds a small repository in a temporary directory and a
stand-in import graph, so the rules are checked without grimp or the real
source tree: a changed test runs itself, a changed conftest its
directory, a changed module every test reaching it or one of its
importers, through helpers and old paths included; a seam directory runs
when either side is affected; documentation selects nothing and an
untraceable change selects everything.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "affected_tests.py"

_TESTS = "packages/pyapprox/tests"
_SRC = "packages/pyapprox/src/pyapprox"


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script() -> ModuleType:
    return _load(SCRIPT, "affected_tests")


class _Graph:
    """Modules and, per module, the modules importing it (transitively)."""

    def __init__(self, downstream: dict[str, set[str]]) -> None:
        self._downstream = downstream
        self._modules = set(downstream).union(*downstream.values())

    @property
    def modules(self) -> set[str]:
        return self._modules

    def find_downstream_modules(
        self, module: str, as_package: bool = False
    ) -> set[str]:
        return self._downstream.get(module, set())


_GRAPH = _Graph(
    {
        "pyapprox.risk.avar": {"pyapprox.surrogates.fit", "pyapprox.surrogates"},
        "pyapprox.risk": set(),
        "pyapprox.kernels.matern": set(),
        "pyapprox.pde.mesh": set(),
    }
)


def _write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _write(tmp_path, f"{_TESTS}/test_repository_check.py")
    _write(
        tmp_path, f"{_TESTS}/risk/test_avar.py", "from pyapprox.risk.avar import A\n"
    )
    # Reaches avar only through its importer surrogates.fit.
    _write(
        tmp_path,
        f"{_TESTS}/surrogates/test_fit.py",
        "def test_f():\n    from pyapprox.surrogates.fit import F\n",
    )
    # Imports pyapprox.surrogates.other, whose package __init__ imports avar.
    _write(
        tmp_path,
        f"{_TESTS}/surrogates/test_other.py",
        "from pyapprox.surrogates.other import O\n",
    )
    # An old path of pyapprox.kernels.
    _write(
        tmp_path,
        f"{_TESTS}/kernels/test_matern.py",
        "import pyapprox.surrogates.kernels.matern\n",  # moved: allow
    )
    _write(tmp_path, f"{_TESTS}/pde/test_mesh.py", "from pyapprox.pde.mesh import M\n")
    _write(tmp_path, f"{_TESTS}/pde/conftest.py")
    _write(tmp_path, f"{_TESTS}/pde/sub/test_deep.py", "import numpy\n")
    # Reaches pde.mesh through a two-deep helper chain.
    _write(tmp_path, "tests/_helpers/__init__.py")
    _write(tmp_path, "tests/_helpers/deep.py", "from pyapprox.pde.mesh import M\n")
    _write(tmp_path, "tests/_helpers/top.py", "from tests._helpers.deep import M\n")
    _write(
        tmp_path,
        f"{_TESTS}/polynomials/test_helper_user.py",
        "from tests._helpers.top import M\n",
    )
    _write(tmp_path, "tests/integration/surrogates__pde/test_seam.py", "import numpy\n")
    return tmp_path


def _files(script: ModuleType, repo: Path, *changed: str) -> set[str]:
    selection = script.select(repo, list(changed), _GRAPH)
    files: set[str] = set(selection.files)
    return files


_ALWAYS = {f"{_TESTS}/test_repository_check.py"}


def test_changed_module_selects_its_tests_and_its_importers_tests(
    script: ModuleType, repo: Path
) -> None:
    files = _files(script, repo, f"{_SRC}/risk/avar.py")
    assert files == _ALWAYS | {
        f"{_TESTS}/risk/test_avar.py",
        f"{_TESTS}/surrogates/test_fit.py",
        # pyapprox.surrogates (its __init__) imports avar.
        f"{_TESTS}/surrogates/test_other.py",
        # The surrogates side of the seam is affected.
        "tests/integration/surrogates__pde/test_seam.py",
    }


def test_old_path_and_helper_chain_are_followed(script: ModuleType, repo: Path) -> None:
    assert _files(script, repo, f"{_SRC}/kernels/matern.py") == _ALWAYS | {
        f"{_TESTS}/kernels/test_matern.py"
    }
    assert _files(script, repo, f"{_SRC}/pde/mesh.py") == _ALWAYS | {
        f"{_TESTS}/pde/test_mesh.py",
        f"{_TESTS}/polynomials/test_helper_user.py",
        "tests/integration/surrogates__pde/test_seam.py",
    }
    # A changed helper selects the tests using it, through other helpers.
    assert _files(script, repo, "tests/_helpers/deep.py") == _ALWAYS | {
        f"{_TESTS}/polynomials/test_helper_user.py"
    }


def test_changed_tests_and_conftests(script: ModuleType, repo: Path) -> None:
    assert _files(script, repo, f"{_TESTS}/risk/test_avar.py") == _ALWAYS | {
        f"{_TESTS}/risk/test_avar.py"
    }
    assert _files(script, repo, f"{_TESTS}/pde/conftest.py") == _ALWAYS | {
        f"{_TESTS}/pde/test_mesh.py",
        f"{_TESTS}/pde/sub/test_deep.py",
    }
    # A deleted test file is not selected.
    assert _files(script, repo, f"{_TESTS}/risk/test_gone.py") == _ALWAYS


def test_data_file_affects_its_package(script: ModuleType, repo: Path) -> None:
    assert _files(script, repo, f"{_SRC}/risk/table.json") == _ALWAYS | {
        f"{_TESTS}/risk/test_avar.py",
        f"{_TESTS}/surrogates/test_fit.py",
        f"{_TESTS}/surrogates/test_other.py",
        "tests/integration/surrogates__pde/test_seam.py",
    }


def test_documentation_repository_files_and_untraceable_changes(
    script: ModuleType, repo: Path
) -> None:
    assert _files(
        script, repo, "docs/guide.md", "packages/pyapprox-tutorials/x.py"
    ) == (_ALWAYS)
    selection = script.select(repo, ["ratchet_baselines.txt"], _GRAPH)
    assert set(selection.files) == _ALWAYS
    assert selection.reasons == ("ratchet_baselines.txt: repository checks only",)
    selection = script.select(repo, ["pyproject.toml"], _GRAPH)
    assert len(selection.files) == selection.total == 9
    assert selection.reasons == ("pyproject.toml: effect not traceable, every test",)
