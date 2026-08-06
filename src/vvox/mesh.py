from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import trimesh

from vvox.errors import InvalidMeshError
from vvox.types import (
    MeshArrays,
    MeshInspection,
    MeshRepairAction,
    MeshRepairReport,
    PreparedMesh,
)

RawMeshInput: TypeAlias = str | Path | MeshArrays | trimesh.Trimesh
MeshInput: TypeAlias = RawMeshInput | PreparedMesh


@dataclass(frozen=True)
class MeshData:
    path: Path | None
    triangles_world: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    repair_report: MeshRepairReport
    prepared_mesh: PreparedMesh | None = None

    @property
    def triangle_count(self) -> int:
        return int(self.triangles_world.shape[0])


def prepare_mesh(source: MeshInput, *, repair: bool = True) -> PreparedMesh:
    """Normalize and validate a mesh once for reuse by downstream algorithms."""

    if isinstance(source, PreparedMesh):
        return source

    loaded, mesh_path = _coerce_mesh_input(source, trimesh)
    source_label = str(mesh_path) if mesh_path is not None else "in-memory mesh"

    if getattr(loaded, "is_empty", True):
        raise InvalidMeshError(f"Mesh is empty: {source_label}")

    if not hasattr(loaded, "faces") or not hasattr(loaded, "vertices"):
        raise InvalidMeshError(f"Unsupported mesh object returned for {source_label}")

    working = loaded.copy()
    actions: list[MeshRepairAction] = []
    notes: list[str] = []

    working = _ensure_triangle_mesh(working, actions)
    working = _normalize_import_mesh(working, actions)
    initial = inspect_mesh(working)

    working = _cleanup_topology(working, trimesh, actions)
    after_cleanup = inspect_mesh(working)

    attempted_repair = False
    repair_backend: str | None = None
    final_mesh = working

    if repair and _needs_advanced_repair(after_cleanup):
        attempted_repair = True
        repair_backend = "pymeshfix"
        try:
            final_mesh = _apply_meshfix(working, trimesh)
            actions.append(
                MeshRepairAction(
                    name="meshfix_repair",
                    applied=True,
                    detail="Ran pymeshfix with joincomp=False and remove_smallest_components=False.",
                )
            )
        except ImportError:
            notes.append(
                "Advanced repair was skipped because pymeshfix is not installed in this environment."
            )
            actions.append(
                MeshRepairAction(
                    name="meshfix_repair",
                    applied=False,
                    detail="pymeshfix is unavailable in the current environment.",
                )
            )
        except Exception as exc:
            notes.append(f"Advanced repair backend failed: {exc}")
            actions.append(
                MeshRepairAction(
                    name="meshfix_repair",
                    applied=False,
                    detail=f"pymeshfix failed with: {exc}",
                )
            )

    final = inspect_mesh(final_mesh)
    report = MeshRepairReport(
        initial=initial,
        after_cleanup=after_cleanup,
        final=final,
        attempted_repair=attempted_repair,
        repair_backend=repair_backend,
        repair_succeeded=final.watertight and final.winding_consistent,
        actions=tuple(actions),
        notes=tuple(notes),
    )

    faces = np.asarray(final_mesh.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise InvalidMeshError(
            "Only triangle meshes are supported", repair_report=report
        )

    vertices = np.asarray(final_mesh.vertices, dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise InvalidMeshError(
            "Mesh contains non-finite coordinates", repair_report=report
        )

    if not report.repair_succeeded:
        raise InvalidMeshError(_format_repair_failure(report), repair_report=report)

    return PreparedMesh(
        vertices=vertices,
        faces=faces,
        repair_report=report,
        source_path=None if mesh_path is None else str(mesh_path),
    )


def validate_prepared_mesh(source: MeshArrays) -> PreparedMesh:
    """Accept an already-prepared mesh without modifying its geometry.

    This is the re-entry point for frameworks that store their own neutral prepared
    surface type. It validates topology and winding but deliberately performs no
    vertex merging, face removal, hole filling, normal repair, or other cleanup.
    """

    if not isinstance(source, MeshArrays):
        raise TypeError("source must be a vvox.MeshArrays instance")
    vertices = np.array(source.vertices, dtype=np.float64, copy=True)
    faces = np.array(source.faces, dtype=np.int64, copy=True)
    inspection_mesh = trimesh.Trimesh(
        vertices=np.array(vertices, copy=True),
        faces=np.array(faces, copy=True),
        process=False,
        validate=False,
    )
    inspection = inspect_mesh(inspection_mesh)
    report = MeshRepairReport(
        initial=inspection,
        after_cleanup=inspection,
        final=inspection,
        attempted_repair=False,
        repair_backend=None,
        repair_succeeded=(inspection.watertight and inspection.winding_consistent),
        actions=(
            MeshRepairAction(
                name="validate_prepared_mesh",
                applied=False,
                detail="Validated caller-prepared arrays without changing geometry.",
            ),
        ),
        notes=("No cleanup or repair operations were run.",),
    )
    invalid_issues = tuple(
        issue for issue in inspection.issues if issue != "multiple_components"
    )
    if invalid_issues:
        raise InvalidMeshError(
            "Prepared mesh validation failed without modifying the input "
            f"(remaining: {', '.join(invalid_issues)})",
            repair_report=report,
        )
    return PreparedMesh(
        vertices=vertices,
        faces=faces,
        repair_report=report,
        source_path=None,
    )


def load_mesh(source: MeshInput, *, repair: bool = True) -> MeshData:
    """Return the backend-neutral view of a raw or already-prepared mesh."""

    prepared = prepare_mesh(source, repair=repair)
    triangles = prepared.vertices[prepared.faces].astype(np.float64, copy=False)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        raise InvalidMeshError(
            "Failed to extract triangle vertices from the mesh",
            repair_report=prepared.repair_report,
        )

    bounds_min = triangles.reshape(-1, 3).min(axis=0)
    bounds_max = triangles.reshape(-1, 3).max(axis=0)
    return MeshData(
        path=None if prepared.source_path is None else Path(prepared.source_path),
        triangles_world=triangles,
        bounds_min=bounds_min.astype(np.float64, copy=False),
        bounds_max=bounds_max.astype(np.float64, copy=False),
        repair_report=prepared.repair_report,
        prepared_mesh=prepared,
    )


def _coerce_mesh_input(source: RawMeshInput, trimesh_module):
    if isinstance(source, (str, Path)):
        mesh_path = Path(source)
        if not mesh_path.exists():
            raise InvalidMeshError(f"Mesh path does not exist: {mesh_path}")

        try:
            loaded = trimesh_module.load(
                mesh_path, force="mesh", process=False, maintain_order=True
            )
        except ModuleNotFoundError as exc:
            if mesh_path.suffix.lower() == ".3mf" and exc.name in {"lxml", "networkx"}:
                raise InvalidMeshError(
                    f"3MF support requires the '{exc.name}' package to be installed in the current environment"
                ) from exc
            raise InvalidMeshError(
                f"Missing dependency while loading mesh: {exc.name}"
            ) from exc
        except Exception as exc:
            raise InvalidMeshError(
                f"Failed to load mesh file '{mesh_path.name}': {exc}"
            ) from exc
        return loaded, mesh_path

    if isinstance(source, MeshArrays):
        loaded = trimesh_module.Trimesh(
            vertices=np.array(source.vertices, copy=True),
            faces=np.array(source.faces, copy=True),
            process=False,
            validate=False,
        )
        return loaded, None

    if isinstance(source, trimesh_module.Scene):
        raise InvalidMeshError(
            "trimesh.Scene input is not supported; combine the scene into a single trimesh.Trimesh first"
        )

    if isinstance(source, trimesh_module.Trimesh):
        return source.copy(), None

    raise InvalidMeshError(
        "Unsupported mesh input; expected a path, trimesh.Trimesh, or vvox.MeshArrays"
    )


def inspect_mesh(mesh) -> MeshInspection:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)

    component_count = _component_count_from_faces(faces)
    boundary_edge_count, nonmanifold_edge_count = _edge_incidence_counts(faces)
    degenerate_face_count = _degenerate_face_count(vertices, faces)
    duplicate_face_count = _duplicate_face_count(faces)
    broken_face_count = _broken_face_count(mesh)

    return MeshInspection(
        vertex_count=len(vertices),
        face_count=len(faces),
        component_count=component_count,
        boundary_edge_count=boundary_edge_count,
        nonmanifold_edge_count=nonmanifold_edge_count,
        degenerate_face_count=degenerate_face_count,
        duplicate_face_count=duplicate_face_count,
        broken_face_count=broken_face_count,
        watertight=bool(mesh.is_watertight),
        winding_consistent=bool(mesh.is_winding_consistent),
    )


def _validate_pitch(pitch: float) -> float:
    pitch = float(pitch)
    if pitch <= 0 or not np.isfinite(pitch):
        raise ValueError("pitch must be positive and finite")
    return pitch


def normalize_grid(
    shape_xyz: tuple[int, int, int] | list[int],
    origin_xyz: tuple[float, float, float] | list[float],
    pitch: float,
) -> tuple[tuple[int, int, int], tuple[float, float, float], float]:
    if len(shape_xyz) != 3:
        raise ValueError("shape_xyz must contain exactly three axis lengths")
    if len(origin_xyz) != 3:
        raise ValueError("origin_xyz must contain exactly three coordinates")

    shape_values = []
    for axis in shape_xyz:
        axis_int = int(axis)
        if axis != axis_int:
            raise ValueError("shape_xyz axis lengths must be integers")
        shape_values.append(axis_int)
    shape = tuple(shape_values)
    if any(axis <= 0 for axis in shape):
        raise ValueError("shape_xyz axis lengths must be positive")

    origin = tuple(float(coord) for coord in origin_xyz)
    if not np.isfinite(np.asarray(origin, dtype=np.float64)).all():
        raise ValueError("origin_xyz coordinates must be finite")

    return shape, origin, _validate_pitch(pitch)


def derive_grid(
    bounds_min: np.ndarray, bounds_max: np.ndarray, pitch: float, padding_voxels: int
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    pitch = _validate_pitch(pitch)
    if padding_voxels < 0:
        raise ValueError("padding_voxels must be non-negative")

    extent = np.maximum(bounds_max - bounds_min, 0.0)
    shape_xyz = tuple(
        int(np.ceil(axis_extent / pitch)) + 2 * padding_voxels for axis_extent in extent
    )
    if any(axis <= 0 for axis in shape_xyz):
        raise InvalidMeshError("Derived grid has a non-positive axis")
    origin_xyz = tuple(float(v) - padding_voxels * pitch for v in bounds_min)
    return shape_xyz, origin_xyz


def triangles_to_voxel_space(
    mesh: MeshData, origin_xyz: tuple[float, float, float], pitch: float
) -> np.ndarray:
    origin = np.asarray(origin_xyz, dtype=np.float64)
    relative = (
        np.asarray(mesh.triangles_world, dtype=np.float64) - origin[None, None, :]
    ) / float(pitch)
    return relative.astype(np.float32)


def _ensure_triangle_mesh(mesh, actions: list[MeshRepairAction]):
    faces = np.asarray(mesh.faces)
    face_width = faces.shape[1] if faces.ndim == 2 else 0
    if face_width == 3:
        actions.append(
            MeshRepairAction(
                name="triangulate",
                applied=False,
                detail="Mesh already used triangle faces.",
            )
        )
        return mesh
    if not hasattr(mesh, "triangulate"):
        raise InvalidMeshError("Only triangle meshes are supported")

    before_face_count = len(mesh.faces)
    triangulated = mesh.triangulate()
    actions.append(
        MeshRepairAction(
            name="triangulate",
            applied=True,
            detail=f"Converted {before_face_count} polygon faces into {len(triangulated.faces)} triangles.",
        )
    )
    return triangulated


def _normalize_import_mesh(mesh, actions: list[MeshRepairAction]):
    working = mesh.copy()

    if hasattr(working, "remove_unreferenced_vertices"):
        before_vertices = len(working.vertices)
        working.remove_unreferenced_vertices()
        removed_vertices = before_vertices - len(working.vertices)
    else:
        removed_vertices = 0
    actions.append(
        MeshRepairAction(
            name="remove_unreferenced_vertices",
            applied=removed_vertices > 0,
            detail=(
                f"Removed {removed_vertices} unreferenced vertices."
                if removed_vertices
                else "No unreferenced vertices detected."
            ),
        )
    )

    if hasattr(working, "merge_vertices"):
        before_vertices = len(working.vertices)
        working.merge_vertices()
        merged_vertices = before_vertices - len(working.vertices)
    else:
        merged_vertices = 0
    actions.append(
        MeshRepairAction(
            name="merge_vertices",
            applied=merged_vertices > 0,
            detail=(
                f"Merged {merged_vertices} duplicate vertices."
                if merged_vertices
                else "No duplicate vertices were merged."
            ),
        )
    )

    return working


def _cleanup_topology(mesh, trimesh_module, actions: list[MeshRepairAction]):
    working = mesh.copy()

    duplicate_removed = _remove_duplicate_faces(working)
    actions.append(
        MeshRepairAction(
            name="drop_duplicate_faces",
            applied=duplicate_removed > 0,
            detail=(
                f"Removed {duplicate_removed} duplicate faces."
                if duplicate_removed
                else "No duplicate faces detected."
            ),
        )
    )

    degenerate_removed = _remove_degenerate_faces(working)
    actions.append(
        MeshRepairAction(
            name="drop_degenerate_faces",
            applied=degenerate_removed > 0,
            detail=(
                f"Removed {degenerate_removed} degenerate faces."
                if degenerate_removed
                else "No degenerate faces detected."
            ),
        )
    )

    if duplicate_removed or degenerate_removed:
        if hasattr(working, "remove_unreferenced_vertices"):
            before_vertices = len(working.vertices)
            working.remove_unreferenced_vertices()
            compacted_vertices = before_vertices - len(working.vertices)
        else:
            compacted_vertices = 0
    else:
        compacted_vertices = 0
    actions.append(
        MeshRepairAction(
            name="compact_vertices_after_face_cleanup",
            applied=compacted_vertices > 0,
            detail=(
                f"Removed {compacted_vertices} vertices left unused after face cleanup."
                if compacted_vertices
                else "Face cleanup did not leave unused vertices behind."
            ),
        )
    )

    filled_holes = False
    if not working.is_watertight and hasattr(working, "fill_holes"):
        filled_holes = bool(working.fill_holes())
        if filled_holes and hasattr(working, "remove_unreferenced_vertices"):
            working.remove_unreferenced_vertices()
    actions.append(
        MeshRepairAction(
            name="fill_small_holes",
            applied=filled_holes,
            detail="Closed one or more small boundary holes."
            if filled_holes
            else "No small boundary holes were closed.",
        )
    )

    normals_fixed = False
    if (
        hasattr(trimesh_module, "repair")
        and hasattr(trimesh_module.repair, "fix_normals")
        and not working.is_winding_consistent
    ):
        trimesh_module.repair.fix_normals(working)
        normals_fixed = bool(working.is_winding_consistent)
    actions.append(
        MeshRepairAction(
            name="fix_normals",
            applied=normals_fixed,
            detail="Normalized inconsistent face winding."
            if normals_fixed
            else "Face winding did not require adjustment.",
        )
    )

    return working


def _apply_meshfix(mesh, trimesh_module):
    try:
        from pymeshfix import MeshFix
    except ImportError as exc:
        raise ImportError("pymeshfix is not installed") from exc

    fixer = MeshFix(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    fixer.repair(joincomp=False, remove_smallest_components=False)
    repaired = trimesh_module.Trimesh(
        vertices=np.asarray(fixer.points),
        faces=np.asarray(fixer.faces),
        process=False,
        validate=False,
    )
    repaired = _ensure_triangle_mesh(repaired, [])
    repaired = _normalize_import_mesh(repaired, [])
    repaired = _cleanup_topology(repaired, trimesh_module, [])
    return repaired


def _needs_advanced_repair(inspection: MeshInspection) -> bool:
    return (
        not inspection.watertight
        or inspection.boundary_edge_count > 0
        or inspection.nonmanifold_edge_count > 0
        or inspection.broken_face_count > 0
    )


def _remove_duplicate_faces(mesh) -> int:
    if not hasattr(mesh, "unique_faces") or not hasattr(mesh, "update_faces"):
        return 0

    before = len(mesh.faces)
    unique_mask = np.asarray(mesh.unique_faces(), dtype=bool)
    if unique_mask.size and unique_mask.shape[0] == before and not unique_mask.all():
        mesh.update_faces(unique_mask)
        return before - int(np.count_nonzero(unique_mask))
    return 0


def _remove_degenerate_faces(mesh) -> int:
    if not hasattr(mesh, "nondegenerate_faces") or not hasattr(mesh, "update_faces"):
        return 0

    before = len(mesh.faces)
    mask = np.asarray(mesh.nondegenerate_faces(), dtype=bool)
    if mask.size and mask.shape[0] == before and not mask.all():
        mesh.update_faces(mask)
        return before - int(np.count_nonzero(mask))
    return 0


def _component_count_from_faces(faces: np.ndarray) -> int:
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return 0

    max_index = int(faces.max(initial=-1))
    if max_index < 0:
        return 0

    parent = np.arange(max_index + 1, dtype=np.int32)
    rank = np.zeros(max_index + 1, dtype=np.uint8)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a == root_b:
            return
        if rank[root_a] < rank[root_b]:
            parent[root_a] = root_b
            return
        if rank[root_a] > rank[root_b]:
            parent[root_b] = root_a
            return
        parent[root_b] = root_a
        rank[root_a] += 1

    for a, b, c in faces:
        union(int(a), int(b))
        union(int(b), int(c))

    used_vertices = np.unique(faces.reshape(-1))
    roots = {find(int(vertex)) for vertex in used_vertices}
    return len(roots)


def _edge_incidence_counts(faces: np.ndarray) -> tuple[int, int]:
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return 0, 0

    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    return boundary, nonmanifold


def _degenerate_face_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return 0

    triangles = vertices[faces]
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    twice_area = np.linalg.norm(np.cross(edges_a, edges_b), axis=1)
    extent = (
        np.ptp(vertices, axis=0) if len(vertices) else np.zeros(3, dtype=np.float64)
    )
    scale = float(max(np.max(extent), 1.0))
    eps = np.finfo(np.float64).eps * scale * scale * 64.0
    repeated_index = (
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 0] == faces[:, 2])
    )
    return int(np.count_nonzero(repeated_index | (twice_area <= eps)))


def _duplicate_face_count(faces: np.ndarray) -> int:
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return 0

    normalized = np.sort(faces, axis=1)
    _, counts = np.unique(normalized, axis=0, return_counts=True)
    return int(np.sum(np.clip(counts - 1, 0, None)))


def _broken_face_count(mesh) -> int:
    broken_faces = getattr(mesh, "broken_faces", None)
    if broken_faces is None:
        return 0
    try:
        return len(broken_faces())
    except Exception:
        return 0


def _format_repair_failure(report: MeshRepairReport) -> str:
    details: list[str] = []
    if report.issues_found:
        details.append(f"found: {', '.join(report.issues_found)}")
    if report.fixed_issues:
        details.append(f"fixed: {', '.join(report.fixed_issues)}")
    if report.remaining_issues:
        details.append(f"remaining: {', '.join(report.remaining_issues)}")
    if report.notes:
        details.append(f"notes: {'; '.join(report.notes)}")
    if not details:
        return "Input mesh could not be prepared as a consistently wound watertight triangle mesh"
    return (
        "Input mesh could not be prepared as a consistently wound watertight "
        f"triangle mesh ({'; '.join(details)})"
    )
