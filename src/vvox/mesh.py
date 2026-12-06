from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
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

# Normalize the welding grid to each part. Keep the original coordinates of
# the first vertex in each bin.
_WELD_FRACTION = 1e-8
_MAX_HOLE_FILL_VOLUME_CHANGE = 0.5
_MAX_MESHFIX_VOLUME_CHANGE = 0.01
# Below this size NumPy inspection takes well under 0.1 s, less than loading
# the optional compiled kernels in a new process.
_COMPILED_INSPECTION_FACES = 50_000


class MeshData:
    """Backend-neutral view of a prepared mesh in world coordinates.

    ``triangles_world`` is gathered from the prepared vertices on first use
    when it is not supplied, so voxelization can transform the shared
    vertices once instead of every triangle corner.
    """

    def __init__(
        self,
        path: Path | None,
        triangles_world: np.ndarray | None,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        repair_report: MeshRepairReport,
        prepared_mesh: PreparedMesh | None = None,
    ) -> None:
        if triangles_world is None and prepared_mesh is None:
            raise ValueError("MeshData needs triangles_world or a prepared mesh")
        self.path = path
        self._triangles_world = triangles_world
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.repair_report = repair_report
        self.prepared_mesh = prepared_mesh

    @property
    def triangles_world(self) -> np.ndarray:
        if self._triangles_world is None:
            prepared = self.prepared_mesh
            self._triangles_world = prepared.vertices[prepared.faces].astype(
                np.float64, copy=False
            )
        return self._triangles_world

    @property
    def triangle_count(self) -> int:
        if self._triangles_world is None:
            return self.prepared_mesh.triangle_count
        return int(self._triangles_world.shape[0])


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

    actions: list[MeshRepairAction] = []
    notes: list[str] = []

    working = _ensure_triangle_mesh(loaded, actions)
    working = _normalize_import_mesh(working, actions)
    lower, upper = working.bounds
    volume_floor = float(np.max(upper - lower)) ** 3 * np.finfo(float).eps * 64
    initial = inspect_mesh(working)
    volume_origin = np.asarray(initial.volume_reference_xyz)
    after_cleanup, volume_issue = _cleanup_topology(
        working, actions, initial, volume_origin, volume_floor
    )

    attempted_repair = False
    repair_backend: str | None = None
    final_mesh = working
    final = after_cleanup

    if (
        repair
        and after_cleanup.face_count
        and not volume_issue
        and not after_cleanup.valid_for_voxelization
    ):
        attempted_repair = True
        repair_backend = "pymeshfix"
        try:
            repaired = _apply_meshfix(working, trimesh)
            inspected = inspect_mesh(repaired, volume_origin)
            final, volume_issue = _cleanup_topology(
                repaired, [], inspected, volume_origin, volume_floor
            )
            final_mesh = repaired
            volume_issue = (
                volume_issue
                or _volume_change_issue(
                    after_cleanup.signed_volume,
                    final.signed_volume,
                    volume_floor,
                    _MAX_MESHFIX_VOLUME_CHANGE,
                    "MeshFix",
                )
                or _enclosed_volume_issue(final, volume_floor, "MeshFix")
            )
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

    if volume_issue:
        notes.append(volume_issue)
    report = MeshRepairReport(
        initial=initial,
        after_cleanup=after_cleanup,
        final=final,
        attempted_repair=attempted_repair,
        repair_backend=repair_backend,
        repair_succeeded=final.valid_for_voxelization and volume_issue is None,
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
    vertices = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int64)
    inspection_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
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
        repair_succeeded=inspection.valid_for_voxelization,
        actions=(
            MeshRepairAction(
                name="validate_prepared_mesh",
                applied=False,
                detail="Validated caller-prepared arrays without changing geometry.",
            ),
        ),
        notes=("No cleanup or repair operations were run.",),
    )
    if not report.repair_succeeded:
        raise InvalidMeshError(
            "Prepared mesh validation failed without modifying the input "
            f"(remaining: {', '.join(inspection.issues)})",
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
    used = np.zeros(len(prepared.vertices), dtype=bool)
    used[prepared.faces.ravel()] = True
    corners = prepared.vertices[used] if not used.all() else prepared.vertices
    return MeshData(
        path=None if prepared.source_path is None else Path(prepared.source_path),
        triangles_world=None,
        bounds_min=corners.min(axis=0).astype(np.float64, copy=False),
        bounds_max=corners.max(axis=0).astype(np.float64, copy=False),
        repair_report=prepared.repair_report,
        prepared_mesh=prepared,
    )


def _coerce_mesh_input(source: RawMeshInput, trimesh_module):
    if isinstance(source, (str, Path)):
        mesh_path = Path(source)
        if not mesh_path.exists():
            raise InvalidMeshError(f"Mesh path does not exist: {mesh_path}")

        try:
            if mesh_path.suffix.lower() == ".stl":
                loaded = _load_stl(mesh_path)
            else:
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


def _load_stl(path: Path):
    # Older trimesh file loaders discard process=False before constructing
    # the mesh. Read the STL facets before any unit-dependent vertex welding.
    with path.open("rb") as stream:
        facets = trimesh.exchange.stl.load_stl(stream)
    if "geometry" in facets:
        # ASCII STL can contain several named solids in the same coordinates.
        return trimesh.util.concatenate(
            [
                trimesh.Trimesh(**solid, process=False)
                for solid in facets["geometry"].values()
            ]
        )
    return trimesh.Trimesh(**facets, process=False)


@lru_cache(maxsize=1)
def _inspection_kernels():
    try:
        from vvox import _inspect_numba
    except ImportError:
        return None
    return _inspect_numba


def inspect_mesh(mesh, volume_origin: np.ndarray | None = None) -> MeshInspection:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)

    kernels = None
    if (
        faces.ndim == 2
        and faces.shape[1] == 3
        and len(faces) >= _COMPILED_INSPECTION_FACES
        # The compiled kernels do not check indices; NumPy raises instead.
        and faces.min() >= 0
        and faces.max() < len(vertices)
    ):
        kernels = _inspection_kernels()
    if kernels is not None:
        vertex_count = int(faces.max()) + 1
        component_count, *table, duplicate_face_count = kernels.topology(
            faces, vertex_count
        )
        component_count = int(component_count)
        duplicate_face_count = int(duplicate_face_count)
        edges = _EdgeTable(*table)
    else:
        kernels = None
        component_count = _component_count_from_faces(faces)
        edges = _edge_table(faces)
    boundary_edges = edges.boundary_edges()
    boundary_edge_count = len(boundary_edges)
    nonmanifold_edge_count = edges.nonmanifold_count()
    consistent = edges.consistent()
    if volume_origin is None:
        volume_origin = (
            vertices.min(axis=0) + np.ptp(vertices, axis=0) / 2
            if len(vertices)
            else np.zeros(3)
        )
        if boundary_edge_count:
            # A planar missing cap contributes zero tetrahedral volume about
            # a point in its plane. Use the same reference at later stages.
            volume_origin += (vertices[boundary_edges] - volume_origin).mean(
                axis=(0, 1)
            )
    if kernels is not None:
        degenerate_face_count, signed_volume = kernels.face_measures(
            vertices, faces, np.asarray(volume_origin, dtype=np.float64)
        )
        degenerate_face_count = int(degenerate_face_count)
        signed_volume = float(signed_volume)
    else:
        corners = _face_corners(vertices, faces)
        normals = _face_normals(*corners)
        degenerate_face_count = int(
            np.count_nonzero(_degenerate_faces(corners, normals))
        )
        signed_volume = float(
            np.einsum("ij,ij->", corners[0] - volume_origin, normals) / 6
        )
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
        watertight=bool(
            len(faces) and boundary_edge_count == 0 and nonmanifold_edge_count == 0
        ),
        winding_consistent=consistent,
        signed_volume=signed_volume,
        volume_reference_xyz=tuple(map(float, volume_origin)),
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
    if (
        getattr(mesh, "_triangles_world", None) is None
        and mesh.prepared_mesh is not None
    ):
        # The same float64 operations per coordinate as below, applied once
        # per shared vertex before gathering the float32 corners.
        prepared = mesh.prepared_mesh
        vertices = ((prepared.vertices - origin) / float(pitch)).astype(np.float32)
        return vertices[prepared.faces]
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


def _normalize_import_mesh(working, actions: list[MeshRepairAction]):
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

    vertices = np.asarray(working.vertices)
    extent = np.ptp(vertices, axis=0).max()
    if not np.isfinite(extent):
        raise InvalidMeshError("Mesh contains non-finite coordinates")
    merged_vertices = 0
    if extent > 0:
        bins = np.rint(
            ((vertices - vertices.min(axis=0)) / extent) / _WELD_FRACTION
        ).astype(np.int64)
        first, inverse = trimesh.grouping.unique_rows(bins, keep_order=True)
        merged_vertices = len(vertices) - len(first)
        if merged_vertices:
            working.update_vertices(first, inverse)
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


def _cleanup_topology(
    working,
    actions: list[MeshRepairAction],
    inspection: MeshInspection,
    volume_origin: np.ndarray,
    volume_floor: float,
) -> tuple[MeshInspection, str | None]:
    duplicate_removed = (
        _remove_duplicate_faces(working) if inspection.duplicate_face_count else 0
    )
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

    degenerate_removed = 0
    if inspection.degenerate_face_count:
        corners = _face_corners(
            np.asarray(working.vertices, dtype=np.float64),
            np.asarray(working.faces, dtype=np.int64),
        )
        degenerate = _degenerate_faces(corners, _face_normals(*corners))
        degenerate_removed = int(degenerate.sum())
        if degenerate_removed:
            working.update_faces(~degenerate)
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

    if duplicate_removed or degenerate_removed:
        inspection = inspect_mesh(working, volume_origin)
    before_fill = inspection
    filled_holes = False
    if inspection.boundary_edge_count:
        working.fill_holes()
        filled_holes = len(working.faces) > inspection.face_count
        if filled_holes:
            working.remove_unreferenced_vertices()
            inspection = inspect_mesh(working, volume_origin)
    actions.append(
        MeshRepairAction(
            name="fill_small_holes",
            applied=filled_holes,
            detail="Closed one or more small boundary holes."
            if filled_holes
            else "No small boundary holes were closed.",
        )
    )

    volume_issue = None
    if filled_holes and before_fill.winding_consistent:
        volume_issue = _volume_change_issue(
            before_fill.signed_volume,
            inspection.signed_volume,
            volume_floor,
            _MAX_HOLE_FILL_VOLUME_CHANGE,
            "Hole filling",
        )
    normals_fixed = False
    if inspection.face_count and not inspection.winding_consistent:
        trimesh.repair.fix_normals(working)
        inspection = inspect_mesh(working, volume_origin)
        normals_fixed = inspection.winding_consistent
    actions.append(
        MeshRepairAction(
            name="fix_normals",
            applied=normals_fixed,
            detail="Normalized inconsistent face winding."
            if normals_fixed
            else "Face winding did not require adjustment.",
        )
    )
    if filled_holes:
        volume_issue = volume_issue or _enclosed_volume_issue(
            inspection, volume_floor, "Hole filling"
        )

    return inspection, volume_issue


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
    return _normalize_import_mesh(repaired, []) if len(repaired.faces) else repaired


def _volume_change_issue(
    before: float | None, after: float | None, floor: float, limit: float, stage: str
) -> str | None:
    if before is None or after is None or abs(before) <= floor:
        return None
    change = abs(after) - abs(before)
    if abs(change) <= max(limit * abs(before), floor):
        return None
    return (
        f"{stage} changed the estimated volume magnitude by {change / abs(before):+.2%} "
        f"(limit {limit:.0%}, signed estimates {before:.8g} to {after:.8g})."
    )


def _enclosed_volume_issue(
    inspection: MeshInspection, floor: float, stage: str
) -> str | None:
    """Refuse a surface that a repair stage closed around no volume.

    Capping a flat open sheet gives a closed two-sided surface that voxelizes
    to nothing. A closed input with zero total volume is not checked here.
    """
    if (
        inspection.face_count
        and inspection.closed_for_winding
        and inspection.signed_volume is not None
        and abs(inspection.signed_volume) <= floor
    ):
        return (
            f"{stage} closed the surface without enclosing any volume "
            f"(signed estimate {inspection.signed_volume:.3g}); the input may be "
            "an open sheet."
        )
    return None


def _remove_duplicate_faces(mesh) -> int:
    faces = np.asarray(mesh.faces)
    keys = trimesh.grouping.hashable_rows(np.sort(faces, axis=1))
    _, groups = np.unique(keys, return_inverse=True)
    # A cyclic permutation preserves parity. Cancel opposing copies and keep
    # the first face with the remaining orientation, if any.
    a, b, c = faces.T
    reversed_orientation = (a > b) ^ (a > c) ^ (b > c)
    signs = np.where(reversed_orientation, -1, 1)
    balance = np.bincount(groups, weights=signs)
    surviving = np.flatnonzero(signs * balance[groups] > 0)
    _, first = np.unique(groups[surviving], return_index=True)
    keep = np.zeros(len(faces), dtype=bool)
    keep[surviving[first]] = True
    mesh.update_faces(keep)
    return len(faces) - len(first)


def _component_count_from_faces(faces: np.ndarray) -> int:
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return 0

    vertices = np.arange(int(faces.max()) + 1)
    parents = vertices.copy()
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    roots = faces
    while len(roots):
        lowest = np.minimum(np.minimum(roots[:, 0], roots[:, 1]), roots[:, 2])
        for corner in roots.T:
            np.minimum.at(parents, corner, lowest)
        # Compress whole paths before joining the remaining components.
        while True:
            grandparents = parents[parents]
            if np.array_equal(grandparents, parents):
                break
            parents = grandparents
        roots = parents[roots]
        roots = roots[(roots[:, 0] != roots[:, 1]) | (roots[:, 1] != roots[:, 2])]
    return int(np.count_nonzero(used & (parents == vertices)))


@dataclass(frozen=True)
class _EdgeTable:
    """Undirected edges with their total and low-to-high directed uses."""

    low: np.ndarray
    high: np.ndarray
    counts: np.ndarray
    forward: np.ndarray

    @property
    def net(self) -> np.ndarray:
        """Forward minus reverse uses; zero for every edge of a closed surface."""
        return 2 * self.forward - self.counts

    def boundary_edges(self) -> np.ndarray:
        single = self.counts == 1
        return np.column_stack((self.low[single], self.high[single]))

    def nonmanifold_count(self) -> int:
        return int(np.count_nonzero(self.counts > 2))

    def consistent(self) -> bool:
        if not len(self.counts):
            return False
        return bool(np.all((self.counts == 1) | (self.net == 0)))


def _edge_table(faces: np.ndarray) -> _EdgeTable:
    empty = np.empty(0, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        return _EdgeTable(empty, empty, empty, empty)

    start = faces.ravel()
    end = np.roll(faces, -1, axis=1).ravel()
    low = np.minimum(start, end)
    high = np.maximum(start, end)
    vertex_count = int(faces.max()) + 1
    if vertex_count < 2**31:
        # One sorted integer per directed use: the edge, then its direction.
        keys = (low * vertex_count + high) * 2 + (start < end)
        keys.sort()
        edge_keys = keys >> 1
        first = np.flatnonzero(
            np.concatenate(([True], edge_keys[1:] != edge_keys[:-1]))
        )
        counts = np.diff(np.append(first, len(keys)))
        forward = np.add.reduceat(keys & 1, first)
        unique = edge_keys[first]
        return _EdgeTable(
            unique // vertex_count, unique % vertex_count, counts, forward
        )

    edges, groups, counts = np.unique(
        np.column_stack((low, high)), axis=0, return_inverse=True, return_counts=True
    )
    groups = groups.reshape(-1)
    forward = np.bincount(groups[start < end], minlength=len(counts))
    return _EdgeTable(edges[:, 0], edges[:, 1], counts, forward)


def _face_corners(vertices: np.ndarray, faces: np.ndarray):
    return vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]


def _face_normals(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.cross(b - a, c - a)


def _duplicate_face_count(faces: np.ndarray) -> int:
    """Faces whose corner set repeats an earlier face, in either direction."""
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 2:
        return 0
    a, b, c = faces.T
    low = np.minimum(np.minimum(a, b), c)
    high = np.maximum(np.maximum(a, b), c)
    middle = a + b + c - low - high
    vertex_count = int(high.max()) + 1
    if vertex_count < 2**21:
        keys = (low * vertex_count + middle) * vertex_count + high
        keys.sort()
        return int(np.count_nonzero(keys[1:] == keys[:-1]))
    _, counts = np.unique(
        np.column_stack((low, middle, high)), axis=0, return_counts=True
    )
    return int(len(faces) - len(counts))


def _degenerate_faces(corners, normals: np.ndarray) -> np.ndarray:
    # A small well-shaped triangle can be a valid part of a much larger mesh.
    # Compare its area to its own squared extent in the same coordinate units.
    a, b, c = corners
    span = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
    scale = np.maximum(np.maximum(span[:, 0], span[:, 1]), span[:, 2])
    size = np.abs(normals)
    size = np.maximum(np.maximum(size[:, 0], size[:, 1]), size[:, 2])
    return size <= (64 * np.finfo(float).eps) * scale * scale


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
        return "Mesh preparation failed"
    return f"Mesh preparation failed ({'; '.join(details)})"
