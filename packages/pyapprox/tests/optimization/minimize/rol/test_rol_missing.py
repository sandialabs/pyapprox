"""Tests verifying graceful behavior when pyrol is not installed."""

import importlib
import sys
from types import ModuleType
from typing import Iterator, Tuple

import pytest

_Modules = Tuple[ModuleType, ModuleType, ModuleType]


@pytest.fixture()
def _hide_pyrol(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Modules]:
    """Temporarily make ``import pyrol`` fail, then reload ROL modules."""
    monkeypatch.setitem(sys.modules, "pyrol", None)
    monkeypatch.setitem(sys.modules, "pyrol.vectors", None)

    # Clear the package_available cache so import_optional_dependency
    # re-evaluates pyrol availability.
    from pyapprox.util.optional_deps import _package_cache

    _cached = _package_cache.pop("pyrol", None)

    import pyapprox.optimization.minimize.rol.rol_optimizer as omod
    import pyapprox.optimization.minimize.rol.rol_result as rmod
    import pyapprox.optimization.minimize.rol.rol_wrappers as wmod

    importlib.reload(wmod)
    importlib.reload(omod)
    importlib.reload(rmod)

    yield wmod, omod, rmod

    # Restore cache and reload so subsequent tests in the session see the real pyrol
    if _cached is not None:
        _package_cache["pyrol"] = _cached
    importlib.reload(wmod)
    importlib.reload(omod)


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


class TestROLMissing:
    @pytest.mark.usefixtures("_hide_pyrol")
    def test_module_import_succeeds_without_pyrol(self) -> None:
        """Importing the ROL modules should never fail, even without pyrol."""

    def test_instantiation_raises_importerror_without_pyrol(
        self, _hide_pyrol: _Modules
    ) -> None:
        """ROLOptimizer() should raise ImportError with a helpful message."""
        _wmod, omod, _rmod = _hide_pyrol
        with pytest.raises(ImportError, match="pyrol"):
            omod.ROLOptimizer(verbosity=0)

    def test_require_pyrol_message(self, _hide_pyrol: _Modules) -> None:
        """_require_pyrol should mention 'pip install pyrol'."""
        wmod, _omod, _rmod = _hide_pyrol
        with pytest.raises(ImportError, match="pip install pyrol"):
            wmod._require_pyrol()
