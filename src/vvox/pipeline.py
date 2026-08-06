from __future__ import annotations

from collections.abc import Iterable
from math import prod

from vvox.backend import enforce_memory_limit
from vvox.backends.selection import BackendName, select_backend
from vvox.errors import MemoryLimitError, UnsupportedOutputError
from vvox.mesh import (
    MeshData,
    MeshInput,
    derive_grid,
    load_mesh,
    normalize_grid,
    triangles_to_voxel_space,
)
from vvox.types import GridMetadata, VoxelizationResult

MAX_DENSE_VOXELS = 1024**3
MAX_SPARSE_AXIS = 4096
VALID_OUTPUTS = {"dense", "sparse"}


def voxelize_mesh(
    path: MeshInput,
    pitch: float,
    outputs: Iterable[str] = ("dense", "sparse"),
    *,
    backend: BackendName | str = "auto",
    device: int = 0,
    padding_voxels: int = 1,
    memory_limit_gb: float | None = None,
    repair: bool = True,
) -> VoxelizationResult:
    requested_outputs = _normalize_outputs(outputs)
    mesh = load_mesh(path, repair=repair)
    shape_xyz, origin_xyz = derive_grid(
        mesh.bounds_min, mesh.bounds_max, pitch, padding_voxels
    )
    metadata = GridMetadata(
        shape_xyz=shape_xyz,
        origin_xyz=origin_xyz,
        pitch=float(pitch),
        padding_voxels=padding_voxels,
    )
    return _voxelize_loaded_mesh(
        mesh, metadata, requested_outputs, backend, device, memory_limit_gb
    )


def voxelize_mesh_on_grid(
    path: MeshInput,
    *,
    shape_xyz: tuple[int, int, int] | list[int],
    origin_xyz: tuple[float, float, float] | list[float],
    pitch: float,
    outputs: Iterable[str] = ("dense", "sparse"),
    backend: BackendName | str = "auto",
    device: int = 0,
    memory_limit_gb: float | None = None,
    repair: bool = True,
) -> VoxelizationResult:
    requested_outputs = _normalize_outputs(outputs)
    mesh = load_mesh(path, repair=repair)
    shape, origin, normalized_pitch = normalize_grid(shape_xyz, origin_xyz, pitch)
    metadata = GridMetadata(
        shape_xyz=shape,
        origin_xyz=origin,
        pitch=normalized_pitch,
        padding_voxels=0,
    )
    return _voxelize_loaded_mesh(
        mesh, metadata, requested_outputs, backend, device, memory_limit_gb
    )


def _voxelize_loaded_mesh(
    mesh: MeshData,
    metadata: GridMetadata,
    requested_outputs: tuple[str, ...],
    backend_name: BackendName | str,
    device: int,
    memory_limit_gb: float | None,
) -> VoxelizationResult:
    _enforce_shape_limits(metadata.shape_xyz, requested_outputs)
    backend = select_backend(backend_name, device=device)
    estimated_bytes = backend.estimate_memory_bytes(
        metadata.shape_xyz,
        mesh.triangle_count,
        requested_outputs,
    )
    enforce_memory_limit(
        estimated_bytes,
        memory_limit_gb,
        memory_kind="device" if backend.name == "cuda" else "host",
    )

    triangles_voxel = triangles_to_voxel_space(
        mesh, metadata.origin_xyz, metadata.pitch
    )
    backend_result = backend.voxelize(triangles_voxel, metadata, requested_outputs)

    return VoxelizationResult(
        metadata=metadata,
        dense=backend_result.dense,
        sparse=backend_result.sparse,
        repair_report=mesh.repair_report,
        prepared_mesh=mesh.prepared_mesh,
        diagnostics=backend_result.diagnostics,
    )


def _normalize_outputs(outputs: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(
        sorted({item.strip().lower() for item in outputs if item.strip()})
    )
    if not normalized:
        raise UnsupportedOutputError("At least one output mode must be requested")
    unknown = sorted(set(normalized) - VALID_OUTPUTS)
    if unknown:
        raise UnsupportedOutputError(f"Unsupported output modes: {', '.join(unknown)}")
    return normalized


def _enforce_shape_limits(
    shape_xyz: tuple[int, int, int], outputs: tuple[str, ...]
) -> None:
    if "dense" in outputs and prod(shape_xyz) > MAX_DENSE_VOXELS:
        raise MemoryLimitError(
            "Dense output is capped at approximately 1024^3 voxels; request sparse-only output for larger jobs"
        )
    if any(axis > MAX_SPARSE_AXIS for axis in shape_xyz):
        raise MemoryLimitError(
            "Sparse voxelization currently supports at most 4096 voxels per axis"
        )
