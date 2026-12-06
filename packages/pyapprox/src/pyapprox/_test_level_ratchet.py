"""Keeping each package's tests at that package's level.

A test file under ``packages/pyapprox/tests/<P>/`` may import P, ``util``
and the packages P depends on in :data:`pyapprox._layering.TARGET`,
directly or transitively; never a package above P or one on P's own
level. A test needing more belongs with the higher package or in
``tests/integration/``. Then P's tests pass with everything above P
deleted, a change to P need only run the tests of P and of the packages
that import it, and P can ship as its own distribution with its tests.

The scan reads the ``ast`` of every ``.py`` file under a package's test
directory, ``conftest.py`` and local helpers included:

- every absolute import counts, at module level or inside a function,
  ``if`` or ``try``;
- an old path of a moved module counts at its new package
  (:data:`pyapprox._moved.MOVED`), and a package living inside another
  (:data:`pyapprox._layering.LOCATIONS`) counts as itself;
- a ``tests/_helpers`` module counts as every package it reaches, through
  other helpers included, so a helper mixing levels is split rather than
  exempted.

A test directory belongs to the package named by its path: ``tests/pde``
holds ``pde``'s tests and ``tests/pde/coupling`` holds ``coupling``'s.
Files directly under ``tests/`` (checks of the whole repository) and
directories starting with ``_`` are not scanned; a test file in a
directory that names no TARGET package fails.

Per package, the number of test files with a forbidden import is recorded
in ``ratchet_baselines.txt`` as ``test-level:<P>=<count>``; under that
file's rule a commit that lowers a count lowers its baseline in the same
commit, and no commit raises one. ``python -m pyapprox._test_level_ratchet``
exits nonzero when a count exceeds its baseline (listing each file and the
packages it may not import), a package with tests has no baseline, a
baseline names a package with no tests, or a test file is unassigned. A
count below its baseline is printed as a notice to lower it and does not
fail, since merging branches lowers counts no single branch could record.
"""

import ast
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from pyapprox._layering import LOCATIONS, TARGET
from pyapprox._moved import MOVED
from pyapprox._moved_ratchet import BASELINE_FILE
from pyapprox._optional_import_ratchet import (
    Count,
    ratchet_notices,
    ratchet_problems,
    read_baseline,
)

TESTS = Path("packages/pyapprox/tests")
HELPERS = Path("tests/_helpers")
HELPER_PREFIX = "tests._helpers"

LEVEL = Count(
    "test-level:",
    "test files import a package above it or on its level",
    "move each to the package it needs or to tests/integration/, or test "
    "against a stand-in at this level",
)

# Dotted location of each TARGET package living inside another.
_LOCATED: dict[str, str] = {
    "pyapprox." + path.replace("/", "."): package for package, path in LOCATIONS.items()
}


def allowed(package: str) -> frozenset[str]:
    """``package``, ``util`` and every package ``package`` depends on in
    TARGET, directly or transitively."""
    reach = {package, "util"}
    stack = [package]
    while stack:
        for dep in TARGET[stack.pop()]:
            if dep not in reach:
                reach.add(dep)
                stack.append(dep)
    return frozenset(reach)


def _under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def _resolve_moved(module: str) -> str:
    """``module`` at its current path, following moves of moves."""
    old_first = sorted(MOVED, key=len, reverse=True)
    for _ in range(len(MOVED) + 1):
        old = next((o for o in old_first if _under(module, o)), None)
        if old is None:
            return module
        module = MOVED[old] + module[len(old) :]
    raise ValueError(f"MOVED has a cycle through {module}")


def _located(name: str) -> str | None:
    """The TARGET package whose dotted location holds ``name``: a
    package living inside another first, else ``pyapprox.<P>``."""
    for prefix, package in _LOCATED.items():
        if _under(name, prefix):
            return package
    parts = name.split(".")
    if len(parts) > 1 and parts[0] == "pyapprox" and parts[1] in TARGET:
        return parts[1]
    return None


def package_of(module: str) -> str | None:
    """The TARGET package an imported ``module`` belongs to, old paths
    resolved; None outside every TARGET package."""
    return _located(_resolve_moved(module))


def imported_names(tree: ast.AST) -> list[str]:
    """Dotted names of every absolute import in ``tree``, nested ones
    included; ``from m import a`` gives ``m`` and ``m.a``, since ``a`` may
    be a submodule."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def _helper(name: str) -> str | None:
    """The ``tests._helpers`` module ``name`` imports, if any."""
    parts = name.split(".")
    if parts[:2] != HELPER_PREFIX.split(".") or len(parts) < 3:
        return None
    return name


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(errors="ignore"))


def _through_helpers(
    names: Iterable[str], helpers: Mapping[str, frozenset[str]]
) -> set[str]:
    """``names`` and everything the helpers among them import."""
    reached = set(names)
    for name in names:
        helper = _helper(name)
        if helper is not None:
            # "tests._helpers.m.f" may name module m or its attribute f.
            reached |= helpers.get(
                helper, helpers.get(helper.rpartition(".")[0], frozenset())
            )
    return reached


def helper_imports(root: Path) -> dict[str, frozenset[str]]:
    """Each ``tests/_helpers`` module (dotted) -> the names it imports, old
    paths resolved, directly or through other helpers."""
    reach: dict[str, set[str]] = {}
    base = root / HELPERS
    for path in sorted(base.rglob("*.py")):
        parts = list(path.relative_to(base).with_suffix("").parts)
        if "__pycache__" in parts:
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join([HELPER_PREFIX, *parts])
        reach[name] = set(map(_resolve_moved, imported_names(_parse(path))))
    changed = True
    while changed:
        changed = False
        for name, names in reach.items():
            grown = _through_helpers(
                list(names), {k: frozenset(v) for k, v in reach.items()}
            )
            if not grown <= names:
                names |= grown
                changed = True
    return {name: frozenset(names) for name, names in reach.items()}


def file_imports(path: Path, helpers: Mapping[str, frozenset[str]]) -> set[str]:
    """The names a test file imports, old paths resolved, through the
    ``tests/_helpers`` modules it uses (``helpers`` from
    :func:`helper_imports`)."""
    names = map(_resolve_moved, imported_names(_parse(path)))
    return _through_helpers(list(names), helpers)


def helper_packages(root: Path) -> dict[str, frozenset[str]]:
    """Each ``tests/_helpers`` module (dotted) -> the TARGET packages it
    reaches, directly or through other helpers."""
    return {
        name: frozenset(p for p in map(package_of, names) if p is not None)
        for name, names in helper_imports(root).items()
    }


def directory_package(directories: Sequence[str]) -> str | None:
    """The TARGET package whose tests a test directory holds."""
    return _located(".".join(["pyapprox", *directories]))


def scan(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Per package with tests under ``root``, its test files that import a
    forbidden package (``path: pkg, ...``), and the test files in a
    directory naming no TARGET package."""
    helpers = helper_imports(root)
    found: dict[str, list[str]] = {}
    unassigned: list[str] = []
    tests = root / TESTS
    for path in sorted(tests.rglob("*.py")):
        relative = path.relative_to(tests)
        parts = relative.parts
        if len(parts) < 2 or parts[0].startswith("_") or "__pycache__" in parts:
            continue
        name = path.relative_to(root).as_posix()
        package = directory_package(parts[:-1])
        if package is None:
            unassigned.append(name)
            continue
        files = found.setdefault(package, [])
        reached = {
            p for n in file_imports(path, helpers) if (p := _located(n)) is not None
        }
        forbidden = sorted(reached - allowed(package))
        if forbidden:
            files.append(f"{name}: {', '.join(forbidden)}")
    return found, unassigned


def check(root: Path) -> tuple[list[str], list[str]]:
    """The problems and the notices for the checkout at ``root``, against
    its baseline file."""
    found, unassigned = scan(root)
    packages = sorted(found)
    baseline = read_baseline(root / BASELINE_FILE, LEVEL)
    problems = [
        f"{name} is in a test directory naming no TARGET package" for name in unassigned
    ]
    problems += ratchet_problems(LEVEL, packages, found, baseline)
    return problems, ratchet_notices(LEVEL, packages, found, baseline)


def main(argv: Sequence[str]) -> int:
    root = Path(__file__).resolve().parents[4]
    problems, notices = check(root)
    for problem in problems:
        print(f"test-level ratchet: {problem}")
    # GitHub Actions shows a ::notice:: line as an annotation.
    for notice in notices:
        print(f"::notice::test-level ratchet: {notice}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
