"""The package imports NGSolve, NEURON and matplotlib only when they are used."""

import subprocess
import sys

import pytest


def _loaded_modules(statement):
    code = (
        f"import sys; {statement}; "
        "print(' '.join(m for m in ('ngsolve', 'netgen', 'neuron', 'matplotlib') "
        "if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.split()


def test_axon_allocation_imports_no_fem_and_no_neuron():
    assert _loaded_modules("import leaddbsinterface.allocate_axons") == []


def test_public_api_is_resolved_on_access():
    import ossdbs

    assert callable(ossdbs.generate_mesh)
    assert ossdbs.Mesh is ossdbs.fem.Mesh
    assert "generate_mesh" in dir(ossdbs)
    with pytest.raises(AttributeError):
        ossdbs.does_not_exist  # noqa: B018
