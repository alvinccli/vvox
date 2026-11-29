from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

from vvox.errors import MemoryLimitError, MissingDependencyError
from vvox.kernels import CUDA_KERNELS

_RAW_MODULE = None
_CUDA_ENV_CONFIGURED = False
_DLL_DIRECTORY_HANDLES: list[Any] = []
_TEMPORARY_CACHE_DIRECTORIES: list[TemporaryDirectory[str]] = []


def _normalize_path(path: str | Path) -> str:
    return str(Path(path).resolve()).casefold()


def _prepend_env_path(path: Path) -> None:
    current = os.environ.get("PATH", "")
    entries = [entry for entry in current.split(os.pathsep) if entry]
    normalized_target = _normalize_path(path)
    if any(_normalize_path(entry) == normalized_target for entry in entries):
        return
    os.environ["PATH"] = str(path) if not current else f"{path}{os.pathsep}{current}"


def _register_windows_dll_directory(path: Path) -> None:
    if os.name != "nt" or not path.exists():
        return
    _prepend_env_path(path)
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if callable(add_dll_directory):
        _DLL_DIRECTORY_HANDLES.append(add_dll_directory(str(path)))


def _cache_directory_is_writable(cache_dir: Path) -> bool:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, prefix=".vvox-write-test-"):
            pass
    except OSError:
        return False
    return True


def _configure_temporary_cupy_cache() -> None:
    os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
    try:
        temporary_cache = TemporaryDirectory(prefix="vvox-cupy-cache-")
    except OSError:
        return
    _TEMPORARY_CACHE_DIRECTORIES.append(temporary_cache)
    os.environ["CUPY_CACHE_DIR"] = temporary_cache.name


def _configure_cupy_cache(prefix: Path) -> None:
    if "CUPY_CACHE_DIR" in os.environ:
        return
    if os.environ.get("CUPY_CACHE_IN_MEMORY") == "1":
        _configure_temporary_cupy_cache()
        return

    cache_dir = prefix / ".vvox-runtime" / "cupy-cache"
    if _cache_directory_is_writable(cache_dir):
        os.environ["CUPY_CACHE_DIR"] = str(cache_dir)
    else:
        _configure_temporary_cupy_cache()


def configure_cuda_environment() -> None:
    global _CUDA_ENV_CONFIGURED
    if _CUDA_ENV_CONFIGURED:
        return

    prefix = Path(sys.prefix)
    cuda_root = prefix / "Library" if os.name == "nt" else prefix
    cuda_bin = cuda_root / "bin"
    environment_bin = prefix / "bin"

    if cuda_bin.exists():
        current_cuda_path = os.environ.get("CUDA_PATH")
        has_valid_cuda_path = (
            bool(current_cuda_path) and (Path(current_cuda_path) / "bin").exists()
        )
        # A POSIX virtual environment has bin/ even when it has no CUDA toolkit.
        has_toolkit_layout = (
            os.name == "nt"
            or (cuda_bin / "nvcc").is_file()
            or (cuda_root / "include" / "cuda_runtime.h").is_file()
        )
        if not has_valid_cuda_path and has_toolkit_layout:
            os.environ["CUDA_PATH"] = str(cuda_root)
        _register_windows_dll_directory(cuda_bin)
        _register_windows_dll_directory(environment_bin)

    _configure_cupy_cache(prefix)

    _CUDA_ENV_CONFIGURED = True


def get_cupy() -> Any:
    configure_cuda_environment()
    try:
        import cupy as cp
    except ImportError as exc:
        raise MissingDependencyError(
            "The CUDA backend requires CuPy; install it with 'pip install vvox[cuda]'"
        ) from exc
    return cp


def ceil_div(numerator: int, denominator: int) -> int:
    return int(ceil(numerator / denominator))


@contextmanager
def use_device(cp: Any, device_id: int):
    with cp.cuda.Device(device_id):
        yield


def get_raw_module(cp: Any):
    global _RAW_MODULE
    if _RAW_MODULE is None:
        _RAW_MODULE = cp.RawModule(
            code=CUDA_KERNELS,
            options=("--std=c++11",),
            name_expressions=(
                "emit_triangle_tiles",
                "count_column_hits",
                "write_column_hits",
                "fill_dense",
                "mark_active_bricks",
                "fill_sparse_bricks",
                "count_column_events_v2",
                "write_column_events_v2",
                "mark_column_event_uncertainty_v2",
                "fill_dense_v2",
                "mark_active_bricks_v2",
                "fill_sparse_bricks_v2",
                "fill_dense_overrides_v2",
                "mark_override_bricks_v2",
                "fill_sparse_overrides_v2",
            ),
        )
    return _RAW_MODULE


def launch_1d(
    kernel: Any, size: int, args: tuple[Any, ...], threads_per_block: int = 128
) -> None:
    if size <= 0:
        return
    blocks = ceil_div(size, threads_per_block)
    kernel((blocks,), (threads_per_block,), args)


def estimate_device_bytes(
    shape_xyz: tuple[int, int, int],
    triangle_count: int,
    *,
    include_dense: bool,
    include_sparse: bool,
    brick_size: int,
) -> int:
    nx, ny, nz = shape_xyz
    voxel_count = nx * ny * nz
    column_count = nx * ny
    estimate = triangle_count * 64
    estimate += column_count * (8 + 8 + 4)
    # Event count varies with projected surface area. Eight crossings per
    # column is a deliberately conservative planning value for ordinary closed
    # meshes; allocation failures remain execution errors and never trigger an
    # automatic backend switch.
    estimate += column_count * 8 * (4 + 1 + 4 + 4)

    if include_dense:
        estimate += ceil_div(voxel_count, 64) * 8

    if include_sparse:
        bx = ceil_div(nx, brick_size)
        by = ceil_div(ny, brick_size)
        bz = ceil_div(nz, brick_size)
        total_bricks = bx * by * bz
        estimate += ceil_div(total_bricks, 64) * 8
        estimate += total_bricks * 4

    return estimate


def enforce_memory_limit(
    estimated_bytes: int,
    memory_limit_gb: float | None,
    *,
    memory_kind: str = "device",
) -> None:
    if memory_limit_gb is None:
        return
    limit_bytes = int(memory_limit_gb * (1024**3))
    if estimated_bytes > limit_bytes:
        raise MemoryLimitError(
            f"Estimated {memory_kind} memory requirement {estimated_bytes / (1024**3):.2f} GiB "
            f"exceeds configured limit {memory_limit_gb:.2f} GiB"
        )
