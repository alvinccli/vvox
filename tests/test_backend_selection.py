from __future__ import annotations

import subprocess
import sys

import pytest

from vvox.backends import selection
from vvox.errors import MissingDependencyError, VoxelizerError


class _Backend:
    def __init__(self, name):
        self.name = name


def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(selection, "cuda_available", lambda device=0: (True, None))
    monkeypatch.setattr(selection, "CudaBackend", lambda device=0: _Backend("cuda"))

    assert selection.select_backend("auto").name == "cuda"


def test_auto_falls_back_to_cpu(monkeypatch):
    from vvox.backends import cpu

    monkeypatch.setattr(
        selection, "cuda_available", lambda device=0: (False, "no CUDA driver")
    )
    monkeypatch.setattr(cpu, "cpu_available", lambda: (True, None))
    monkeypatch.setattr(cpu, "CpuBackend", lambda: _Backend("cpu"))

    assert selection.select_backend("auto").name == "cpu"


def test_auto_reports_both_missing_backends(monkeypatch):
    from vvox.backends import cpu

    monkeypatch.setattr(
        selection, "cuda_available", lambda device=0: (False, "no CUDA driver")
    )
    monkeypatch.setattr(cpu, "cpu_available", lambda: (False, "Numba missing"))

    with pytest.raises(MissingDependencyError, match="No voxelization backend"):
        selection.select_backend("auto")


def test_auto_does_not_reinterpret_nonzero_cuda_device_as_cpu(monkeypatch):
    monkeypatch.setattr(
        selection, "cuda_available", lambda device=0: (False, "device missing")
    )

    with pytest.raises(VoxelizerError, match="device 2"):
        selection.select_backend("auto", device=2)


def test_cpu_rejects_cuda_device_index():
    with pytest.raises(ValueError, match="requires device=0"):
        selection.select_backend("cpu", device=1)


def test_invalid_backend_name_is_rejected():
    with pytest.raises(ValueError, match="auto, cuda, cpu"):
        selection.select_backend("metal")


def test_importing_package_loads_neither_backend_dependency():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, vvox; print('cupy' in sys.modules, 'numba' in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.strip() == "False False"
