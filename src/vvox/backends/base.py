from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from vvox.types import (
    DenseGrid,
    GridMetadata,
    SparseBrickGrid,
    VoxelizationDiagnostics,
)


@dataclass(frozen=True)
class BackendResult:
    dense: DenseGrid | None
    sparse: SparseBrickGrid | None
    diagnostics: VoxelizationDiagnostics


class VoxelizationBackend(Protocol):
    name: str

    def estimate_memory_bytes(
        self,
        shape_xyz: tuple[int, int, int],
        triangle_count: int,
        outputs: tuple[str, ...],
    ) -> int: ...

    def voxelize(
        self,
        triangles_voxel: np.ndarray,
        metadata: GridMetadata,
        outputs: tuple[str, ...],
    ) -> BackendResult: ...
