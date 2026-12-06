"""Select the tests a change can affect.

    python scripts/affected_tests.py [--base REF] [PATH ...]

Prints the selected test files, one per line, for ``pytest``; why each
rule fired, and how many files were selected, go to stderr. The changed
files are the PATHs given, or else those ``git diff --name-only REF``
reports plus untracked ones. REF defaults to ``HEAD`` (uncommitted
work); on a branch, pass its branch point, e.g. ``--base dev/main``.

A test file is selected when

- it changed;
- a ``conftest.py`` or another non-test file in its directory, or in one
  above it within its test root, changed;
- a module it imports is affected, or a package containing one (whose
  ``__init__`` runs on import). A changed source module is affected, and
  so is every module importing it, directly or not, function-level
  imports included (grimp, over pyapprox and pyapprox_benchmarks). A
  changed data file under a source package affects every module of that
  package. Imports are read as the test-level ratchet reads them
  (:func:`pyapprox._test_level_ratchet.file_imports`): old paths
  resolved, through ``tests/_helpers``, and a changed helper is affected
  itself;
- it is in ``tests/integration/<a>__<b>/`` and an affected module belongs
  to package a or b, since an injected seam is not an import edge.

Test files directly under a test root check the whole repository and are
always selected. A change to documentation or to pyapprox-tutorials
selects nothing more; one to ``scripts/``, ``ratchet_baselines.txt`` or
``.importlinter`` only the repository checks. Any other change
(``pyproject.toml``, the root ``conftest.py``, CI configuration,
requirements) selects every test, since its effect cannot be traced.

This is for fast local and branch runs; the full suite on dev/main stays
the backstop. It cannot see a module named only in a string
(``importlib.import_module``, a ``mock.patch`` target) or a data file a
test reads from outside its own directory.
"""

import argparse
import subprocess  # nosec B404: runs git with fixed arguments
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence

from pyapprox._test_level_ratchet import (
    HELPER_PREFIX,
    HELPERS,
    file_imports,
    helper_imports,
    package_of,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (Path("packages/pyapprox/src"), Path("packages/pyapprox-benchmarks/src"))
GRAPH_PACKAGES = ("pyapprox", "pyapprox_benchmarks")
TEST_ROOTS = (
    Path("packages/pyapprox/tests"),
    Path("packages/pyapprox-benchmarks/tests"),
    Path("tests/integration"),
)
INTEGRATION = Path("tests/integration")
NO_TESTS = ("docs/", "packages/pyapprox-tutorials/")
DOC_SUFFIXES = frozenset({".md", ".qmd", ".rst", ".tex", ".bib"})
REPOSITORY_ONLY = ("scripts/", "ratchet_baselines.txt", ".importlinter")


class ImportGraph(Protocol):
    """The part of a grimp import graph the selection reads."""

    @property
    def modules(self) -> set[str]: ...

    def find_downstream_modules(
        self, module: str, as_package: bool = False
    ) -> set[str]: ...


@dataclass(frozen=True)
class Selection:
    """Selected test files (paths relative to the root) and the reasons."""

    files: tuple[str, ...]
    reasons: tuple[str, ...]
    total: int


def _is_test_file(path: Path) -> bool:
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def _test_files(root: Path, directory: Path) -> Iterator[Path]:
    """Test files under ``root / directory``, relative to ``root``."""
    base = root / directory
    if not base.is_dir():
        return
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" not in path.parts and _is_test_file(path):
            yield path.relative_to(root)


def _under(path: Path, directory: Path) -> bool:
    return directory in path.parents


def _dotted(relative: Path, prefix: str = "") -> str:
    """The dotted module name of a file at ``relative``, under ``prefix``."""
    parts = [prefix] if prefix else []
    parts += relative.with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _prefixes(name: str) -> Iterator[str]:
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        yield ".".join(parts[:end])


@dataclass
class _Changes:
    """What the changed files touch, before the import graph is read."""

    modules: set[str]
    helpers: set[str]
    tests: set[Path]
    directories: set[Path]
    full: list[str]
    repository: list[str]


def _classify(changed: Iterable[str], graph: ImportGraph) -> _Changes:
    found = _Changes(set(), set(), set(), set(), [], [])
    for name in changed:
        path = Path(name)
        source = next((s for s in SOURCES if _under(path, s)), None)
        test_root = next((t for t in TEST_ROOTS if _under(path, t)), None)
        if source is not None:
            relative = path.relative_to(source)
            if path.suffix in (".py", ".pyi"):
                found.modules.add(_dotted(relative))
            else:
                package = _dotted(relative.parent / "__init__.py")
                found.modules |= {
                    m
                    for m in graph.modules
                    if m == package or m.startswith(package + ".")
                }
        elif _under(path, HELPERS):
            found.helpers.add(_dotted(path.relative_to(HELPERS), HELPER_PREFIX))
        elif test_root is not None:
            if _is_test_file(path):
                found.tests.add(path)
            else:
                found.directories.add(path.parent)
        elif name.startswith(NO_TESTS) or path.suffix in DOC_SUFFIXES:
            continue
        elif name.startswith(REPOSITORY_ONLY):
            found.repository.append(name)
        else:
            found.full.append(name)
    return found


def select(root: Path, changed: Sequence[str], graph: ImportGraph) -> Selection:
    """The test files under ``root`` that the ``changed`` files (paths
    relative to ``root``) can affect, given the source import graph."""
    every = [p for t in TEST_ROOTS for p in _test_files(root, t)]
    changes = _classify(changed, graph)
    if changes.full:
        untraced = tuple(f"{n}: effect not traceable, every test" for n in changes.full)
        return Selection(tuple(p.as_posix() for p in every), untraced, len(every))
    reasons: list[str] = []
    affected = set(changes.modules) | changes.helpers
    for module in changes.modules & graph.modules:
        affected |= graph.find_downstream_modules(module)
    if changes.modules:
        reasons.append(
            f"{len(changes.modules)} changed modules, {len(affected)} affected "
            "with their importers"
        )
    selected = {p for p in every if p.parent in TEST_ROOTS}
    selected |= {p for p in changes.tests if (root / p).exists()}
    for directory in sorted(changes.directories):
        reasons.append(f"{directory}: a conftest or helper there changed")
        selected |= {p for p in every if _under(p, directory)}
    seams = {p for m in affected if (p := package_of(m)) is not None}
    for directory in sorted((root / INTEGRATION).glob("*__*")):
        sides = set(directory.name.split("__"))
        if sides & seams:
            reasons.append(f"{directory.name}: a side of the seam is affected")
            relative = directory.relative_to(root)
            selected |= {p for p in every if _under(p, relative)}
    if affected:
        helpers = helper_imports(root)
        for path in every:
            if path in selected:
                continue
            names = file_imports(root / path, helpers)
            if any(prefix in affected for n in names for prefix in _prefixes(n)):
                selected.add(path)
    reasons += [f"{n}: repository checks only" for n in changes.repository]
    files = tuple(sorted(p.as_posix() for p in selected))
    return Selection(files, tuple(reasons), len(every))


def _git(*args: str) -> list[str]:
    result = subprocess.run(  # nosec B603: fixed git arguments
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [line for line in result.stdout.splitlines() if line]


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="changed files, relative to the root")
    parser.add_argument("--base", default="HEAD", help="git ref to diff against")
    args = parser.parse_args(argv)
    changed = args.paths or (
        _git("diff", "--name-only", args.base)
        + _git("ls-files", "--others", "--exclude-standard")
    )
    import grimp

    graph = grimp.build_graph(*GRAPH_PACKAGES)
    selection = select(ROOT, changed, graph)
    for reason in selection.reasons:
        print(reason, file=sys.stderr)
    print(
        f"selected {len(selection.files)} of {selection.total} test files",
        file=sys.stderr,
    )
    for name in selection.files:
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
