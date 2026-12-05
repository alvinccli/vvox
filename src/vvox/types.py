from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

ArrayOrder = Literal["zyx", "xyz"]


@dataclass(frozen=True)
class MeshArrays:
    """Framework-independent triangle mesh input backed by NumPy arrays."""

    vertices: ArrayLike
    faces: ArrayLike

    def __post_init__(self) -> None:
        vertices_input = np.asarray(self.vertices)
        if (
            vertices_input.ndim != 2
            or vertices_input.shape[1] != 3
            or vertices_input.shape[0] == 0
        ):
            raise ValueError("vertices must have nonempty shape (V, 3)")
        if not np.issubdtype(vertices_input.dtype, np.number) or np.issubdtype(
            vertices_input.dtype, np.complexfloating
        ):
            raise ValueError("vertices must contain real numeric coordinates")

        vertices = np.array(vertices_input, dtype=np.float64, copy=True)
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must contain only finite coordinates")

        faces_input = np.asarray(self.faces)
        if (
            faces_input.ndim != 2
            or faces_input.shape[1] != 3
            or faces_input.shape[0] == 0
        ):
            raise ValueError("faces must have nonempty shape (F, 3)")
        if not np.issubdtype(faces_input.dtype, np.integer):
            raise ValueError("faces must contain integer vertex indices")

        minimum_index = int(faces_input.min())
        maximum_index = int(faces_input.max())
        if minimum_index < 0 or maximum_index >= len(vertices):
            raise ValueError("faces contain vertex indices outside the vertices array")

        faces = np.array(faces_input, dtype=np.int64, copy=True)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True)
class GridMetadata:
    shape_xyz: tuple[int, int, int]
    origin_xyz: tuple[float, float, float]
    pitch: float
    padding_voxels: int

    @property
    def voxel_count(self) -> int:
        nx, ny, nz = self.shape_xyz
        return nx * ny * nz


@dataclass(frozen=True)
class MeshInspection:
    vertex_count: int
    face_count: int
    component_count: int
    boundary_edge_count: int
    nonmanifold_edge_count: int
    degenerate_face_count: int
    duplicate_face_count: int
    broken_face_count: int
    watertight: bool
    winding_consistent: bool
    signed_volume: float | None = None
    volume_reference_xyz: tuple[float, float, float] | None = None

    @property
    def closed_for_winding(self) -> bool:
        """Every edge has equal forward and reverse incidence."""
        return (
            self.face_count > 0
            and self.boundary_edge_count == 0
            and self.winding_consistent
        )

    @property
    def valid_for_voxelization(self) -> bool:
        return (
            self.closed_for_winding
            and self.degenerate_face_count == 0
            and self.duplicate_face_count == 0
            and self.broken_face_count == 0
        )

    @property
    def issues(self) -> tuple[str, ...]:
        issues: list[str] = []
        if not self.watertight:
            issues.append("non_watertight")
        if self.component_count > 1:
            issues.append("multiple_components")
        if self.boundary_edge_count > 0:
            issues.append("open_boundaries")
        if self.nonmanifold_edge_count > 0:
            issues.append("nonmanifold_edges")
        if self.degenerate_face_count > 0:
            issues.append("degenerate_faces")
        if self.duplicate_face_count > 0:
            issues.append("duplicate_faces")
        if self.broken_face_count > 0:
            issues.append("broken_faces")
        if not self.winding_consistent:
            issues.append("inconsistent_winding")
        return tuple(issues)

    def to_dict(self) -> dict[str, object]:
        return {
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "component_count": self.component_count,
            "boundary_edge_count": self.boundary_edge_count,
            "nonmanifold_edge_count": self.nonmanifold_edge_count,
            "degenerate_face_count": self.degenerate_face_count,
            "duplicate_face_count": self.duplicate_face_count,
            "broken_face_count": self.broken_face_count,
            "watertight": self.watertight,
            "winding_consistent": self.winding_consistent,
            "closed_for_winding": self.closed_for_winding,
            "signed_volume": self.signed_volume,
            "volume_reference_xyz": list(self.volume_reference_xyz)
            if self.volume_reference_xyz is not None
            else None,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class MeshRepairAction:
    name: str
    applied: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "applied": self.applied,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MeshRepairReport:
    initial: MeshInspection
    after_cleanup: MeshInspection
    final: MeshInspection
    attempted_repair: bool
    repair_backend: str | None
    repair_succeeded: bool
    actions: tuple[MeshRepairAction, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def volume_change_fraction(self) -> float | None:
        before, after = self.initial.signed_volume, self.final.signed_volume
        if before is None or before == 0 or after is None:
            return None
        return (abs(after) - abs(before)) / abs(before)

    @property
    def issues_found(self) -> tuple[str, ...]:
        seen: set[str] = set()
        ordered: list[str] = []
        for issue in (*self.initial.issues, *self.after_cleanup.issues):
            if issue not in seen:
                seen.add(issue)
                ordered.append(issue)
        return tuple(ordered)

    @property
    def fixed_issues(self) -> tuple[str, ...]:
        final_issues = set(self.final.issues)
        return tuple(issue for issue in self.issues_found if issue not in final_issues)

    @property
    def remaining_issues(self) -> tuple[str, ...]:
        return self.final.issues

    @property
    def fix_counts(self) -> dict[str, int]:
        initial = self.initial
        cleanup = self.after_cleanup
        final = self.final
        return {
            "components_closed": max(initial.component_count, cleanup.component_count)
            - final.component_count,
            "boundary_edges_closed": max(
                initial.boundary_edge_count, cleanup.boundary_edge_count
            )
            - final.boundary_edge_count,
            "nonmanifold_edges_removed": max(
                initial.nonmanifold_edge_count, cleanup.nonmanifold_edge_count
            )
            - final.nonmanifold_edge_count,
            "degenerate_faces_removed": max(
                initial.degenerate_face_count, cleanup.degenerate_face_count
            )
            - final.degenerate_face_count,
            "duplicate_faces_removed": max(
                initial.duplicate_face_count, cleanup.duplicate_face_count
            )
            - final.duplicate_face_count,
            "broken_faces_removed": max(
                initial.broken_face_count, cleanup.broken_face_count
            )
            - final.broken_face_count,
            "vertex_count_delta": final.vertex_count - initial.vertex_count,
            "face_count_delta": final.face_count - initial.face_count,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "attempted_repair": self.attempted_repair,
            "repair_backend": self.repair_backend,
            "repair_succeeded": self.repair_succeeded,
            "volume_change_fraction": self.volume_change_fraction,
            "issues_found": list(self.issues_found),
            "fixed_issues": list(self.fixed_issues),
            "remaining_issues": list(self.remaining_issues),
            "fix_counts": self.fix_counts,
            "initial": self.initial.to_dict(),
            "after_cleanup": self.after_cleanup.to_dict(),
            "final": self.final.to_dict(),
            "actions": [action.to_dict() for action in self.actions],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class PreparedMesh:
    """Validated triangle surface after cleanup and optional repair.

    Coordinates are unitless to this package: callers must keep vertices and any
    requested voxel grid in the same explicitly chosen coordinate system.
    """

    vertices: ArrayLike
    faces: ArrayLike
    repair_report: MeshRepairReport
    source_path: str | None = None

    def __post_init__(self) -> None:
        arrays = MeshArrays(vertices=self.vertices, faces=self.faces)
        if not self.repair_report.repair_succeeded:
            raise ValueError("prepared mesh requires a successful repair report")
        if len(arrays.vertices) != self.repair_report.final.vertex_count:
            raise ValueError("prepared vertices do not match the final inspection")
        if len(arrays.faces) != self.repair_report.final.face_count:
            raise ValueError("prepared faces do not match the final inspection")
        arrays.vertices.setflags(write=False)
        arrays.faces.setflags(write=False)
        object.__setattr__(self, "vertices", arrays.vertices)
        object.__setattr__(self, "faces", arrays.faces)
        if self.source_path is not None:
            object.__setattr__(self, "source_path", str(self.source_path))

    @property
    def triangle_count(self) -> int:
        return int(len(self.faces))

    @property
    def bounds_min(self) -> np.ndarray:
        return np.min(self.vertices, axis=0)

    @property
    def bounds_max(self) -> np.ndarray:
        return np.max(self.vertices, axis=0)

    def to_mesh_arrays(self) -> MeshArrays:
        """Return a defensive copy using the package's raw-array input type."""

        return MeshArrays(vertices=self.vertices, faces=self.faces)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_path": self.source_path,
            "vertex_count": int(len(self.vertices)),
            "triangle_count": int(len(self.faces)),
            "bounds_min": [float(value) for value in self.bounds_min],
            "bounds_max": [float(value) for value in self.bounds_max],
            "repair": self.repair_report.to_dict(),
        }


@dataclass(frozen=True)
class DenseGrid:
    metadata: GridMetadata
    packed_bits: np.ndarray

    def __post_init__(self) -> None:
        packed = np.asarray(self.packed_bits, dtype=np.uint64)
        object.__setattr__(self, "packed_bits", packed.reshape(-1))

    def to_numpy(self, order: ArrayOrder = "xyz") -> np.ndarray:
        """Unpack occupancy, using geometric ``(x, y, z)`` order by default."""

        nx, ny, nz = self.metadata.shape_xyz
        voxel_count = self.metadata.voxel_count
        if self.packed_bits.size * 64 < voxel_count:
            raise ValueError("Packed dense grid has too few words for its shape")
        words = np.ascontiguousarray(self.packed_bits, dtype="<u8")
        bits = np.unpackbits(words.view(np.uint8), count=voxel_count, bitorder="little")
        dense_zyx = bits.reshape((nz, ny, nx))
        if order == "zyx":
            return dense_zyx
        if order == "xyz":
            return np.transpose(dense_zyx, (2, 1, 0))
        raise ValueError(f"Unsupported array order: {order}")


@dataclass(frozen=True)
class SparseBrickGrid:
    metadata: GridMetadata
    brick_size: int
    brick_coords: np.ndarray
    brick_words: np.ndarray

    def __post_init__(self) -> None:
        coords = np.asarray(self.brick_coords, dtype=np.int32)
        words = np.asarray(self.brick_words, dtype=np.uint64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("brick_coords must have shape (N, 3)")
        if words.ndim != 2 or words.shape[1] != 8 or words.shape[0] != coords.shape[0]:
            raise ValueError("brick_words must have shape (N, 8)")
        object.__setattr__(self, "brick_coords", coords)
        object.__setattr__(self, "brick_words", words)

    def to_dense(self, order: ArrayOrder = "xyz") -> np.ndarray:
        """Expand sparse bricks, using ``(x, y, z)`` order by default."""

        nx, ny, nz = self.metadata.shape_xyz
        if self.brick_size != 8:
            raise ValueError("Sparse brick words require a brick size of 8")
        packed = np.zeros((nz, ny, (nx + 7) // 8), dtype=np.uint8)
        # Each byte holds one eight-voxel X row. Scatter the same row of all
        # bricks together, clipping the final partial brick along each axis.
        rows = np.ascontiguousarray(self.brick_words, dtype="<u8").view(np.uint8)
        rows = rows.reshape(-1, 8, 8)
        bx, by, bz = self.brick_coords.astype(np.intp, copy=False).T
        for dz in range(min(nz, 8)):
            z = bz * 8 + dz
            for dy in range(min(ny, 8)):
                y = by * 8 + dy
                valid = (z < nz) & (y < ny)
                packed[z[valid], y[valid], bx[valid]] = rows[valid, dz, dy]
        dense = np.unpackbits(packed, axis=2, count=nx, bitorder="little")
        if order == "zyx":
            return dense
        if order == "xyz":
            return np.transpose(dense, (2, 1, 0))
        raise ValueError(f"Unsupported array order: {order}")


@dataclass(frozen=True)
class VoxelizationDiagnostics:
    backend: str = "unknown"
    semantics_version: int = 1
    float32_columns: int = 0
    float32_uncertain: int = 0
    float64_resolved: int = 0
    exact_resolved: int = 0
    unresolved_columns: int = 0
    uncertainty_reasons: tuple[tuple[str, int], ...] = ()
    odd_columns_detected: int = 0
    odd_columns_resolved: int = 0
    odd_columns_remaining: int = 0
    fallback_offsets_tested: tuple[tuple[float, float], ...] = ()
    applied_fallbacks: tuple[tuple[float, float, int], ...] = ()

    @property
    def parity_fallback_applied(self) -> bool:
        return self.odd_columns_detected > 0

    @property
    def robust_resolution_applied(self) -> bool:
        return self.float32_uncertain > 0

    @property
    def has_details(self) -> bool:
        return (
            self.backend != "unknown"
            or self.semantics_version != 1
            or self.parity_fallback_applied
            or self.robust_resolution_applied
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "semantics_version": self.semantics_version,
            "float32_columns": self.float32_columns,
            "float32_uncertain": self.float32_uncertain,
            "float64_resolved": self.float64_resolved,
            "exact_resolved": self.exact_resolved,
            "unresolved_columns": self.unresolved_columns,
            "uncertainty_reasons": {
                name: int(count) for name, count in self.uncertainty_reasons
            },
            "odd_columns_detected": self.odd_columns_detected,
            "odd_columns_resolved": self.odd_columns_resolved,
            "odd_columns_remaining": self.odd_columns_remaining,
            "fallback_offsets_tested": [
                {"offset_xy_voxels": [float(dx), float(dy)]}
                for dx, dy in self.fallback_offsets_tested
            ],
            "applied_fallbacks": [
                {
                    "offset_xy_voxels": [float(dx), float(dy)],
                    "resolved_columns": int(resolved_columns),
                }
                for dx, dy, resolved_columns in self.applied_fallbacks
            ],
        }


@dataclass(frozen=True)
class VoxelizationResult:
    metadata: GridMetadata
    dense: DenseGrid | None = None
    sparse: SparseBrickGrid | None = None
    repair_report: MeshRepairReport | None = None
    prepared_mesh: PreparedMesh | None = None
    diagnostics: VoxelizationDiagnostics | None = None

    def to_numpy(self, order: ArrayOrder = "xyz") -> np.ndarray:
        """Return ``uint8`` occupancy in ``(x, y, z)`` order by default.

        This is a vvox convenience method, not a method of ``np.ndarray``.
        Dense output is preferred when both representations are available.
        """
        if self.dense is not None:
            return self.dense.to_numpy(order=order)
        if self.sparse is not None:
            return self.sparse.to_dense(order=order)
        raise ValueError("VoxelizationResult contains neither dense nor sparse output")
