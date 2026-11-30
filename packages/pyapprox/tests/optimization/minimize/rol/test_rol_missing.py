"""Tests verifying graceful behavior when pyrol is not installed."""

import importlib
import sys

import pytest

_STATELESS_ROL_MODULES = [
    "pyapprox.optimization.minimize.rol." + name
    for name in (
        "rol_vector",
        "rol_update",
        "rol_objective",
        "rol_constraint",
        "rol_linear",
        "rol_solver",
        "rol_inexact",
        "rol_inexact_solver",
    )
] + ["pyapprox.surrogates.supn.fitters.rol_parameters"]


@pytest.mark.parametrize("module", _STATELESS_ROL_MODULES)
def test_import_names_the_rol_extra_without_pyrol(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each module importing pyrol raises the extra's install message;
    monkeypatch restores the real modules afterwards."""
    monkeypatch.setitem(sys.modules, "pyrol", None)
    monkeypatch.setitem(sys.modules, "pyrol.pyrol", None)
    # A module importing only from pyrol.pyrol.ROL finds it in sys.modules.
    monkeypatch.setitem(sys.modules, "pyrol.pyrol.ROL", None)
    for name in list(sys.modules):
        if name in _STATELESS_ROL_MODULES:
            monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r"pip install pyapprox\[rol\]"):
        importlib.import_module(module)
