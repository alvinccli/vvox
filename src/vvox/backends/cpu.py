from __future__ import annotations

from functools import lru_cache
from math import ceil

import numpy as np

from vvox.backends.base import BackendResult
from vvox.errors import MissingDependencyError
from vvox.robust import pack_overrides, resolve_columns_robustly
from vvox.semantics import (
    BRICK_SIZE,
    SEMANTICS_VERSION,
    TILE_SIZE,
    UncertaintyReason,
)
from vvox.types import (
    DenseGrid,
    GridMetadata,
    SparseBrickGrid,
    VoxelizationDiagnostics,
)


class CpuBackend:
    name = "cpu"

    def __init__(self, device: int = 0) -> None:
        if int(device) != 0:
            raise ValueError(
                "device applies only to CUDA; the CPU backend requires device=0"
            )
        _require_numba()

    def estimate_memory_bytes(
        self,
        shape_xyz: tuple[int, int, int],
        triangle_count: int,
        outputs: tuple[str, ...],
    ) -> int:
        nx, ny, nz = shape_xyz
        columns = nx * ny
        estimate = triangle_count * 96 + columns * 40
        # A tiled surface normally has O(F) references and crossings. The
        # multiplier includes both count/write passes and sort scratch space.
        estimate += max(triangle_count * 16, columns) * 32
        if "dense" in outputs:
            estimate += ((nx * ny * nz + 63) // 64) * 8
        if "sparse" in outputs:
            brick_count = (
                ceil(nx / BRICK_SIZE) * ceil(ny / BRICK_SIZE) * ceil(nz / BRICK_SIZE)
            )
            estimate += brick_count * 5
        return int(estimate)

    def voxelize(
        self,
        triangles_voxel: np.ndarray,
        metadata: GridMetadata,
        outputs: tuple[str, ...],
    ) -> BackendResult:
        kernels = _numba_kernels()
        triangles = np.ascontiguousarray(triangles_voxel, dtype=np.float32)
        nx, ny, nz = metadata.shape_xyz
        column_count = nx * ny

        hit_offsets, depths, contributions, depth_errors, uncertainty = (
            _collect_column_events(kernels, triangles, nx, ny)
        )
        if depths.size:
            kernels.mark_event_uncertainty(
                hit_offsets, depths, contributions, depth_errors, uncertainty
            )

        interval_counts = np.zeros(column_count, dtype=np.int64)
        kernels.count_intervals(
            hit_offsets, depths, contributions, uncertainty, nz, interval_counts
        )
        interval_offsets = np.empty(column_count + 1, dtype=np.int64)
        interval_offsets[0] = 0
        np.cumsum(interval_counts, out=interval_offsets[1:])
        interval_starts = np.empty(int(interval_offsets[-1]), dtype=np.int32)
        interval_ends = np.empty(int(interval_offsets[-1]), dtype=np.int32)
        kernels.write_intervals(
            hit_offsets,
            depths,
            contributions,
            uncertainty,
            nz,
            interval_offsets,
            interval_starts,
            interval_ends,
        )

        flagged = np.flatnonzero(uncertainty).astype(np.int32)
        tile_candidates = None
        if flagged.size:
            tile_offsets, tile_triangle_ids, tile_nx = _build_tile_candidates(
                triangles, nx, ny
            )
            flagged_tiles = (flagged % nx) // TILE_SIZE + tile_nx * (
                (flagged // nx) // TILE_SIZE
            )
            tile_candidates = (tile_offsets, tile_triangle_ids, flagged_tiles)
        overrides, float64_resolved, exact_resolved = resolve_columns_robustly(
            triangles,
            flagged,
            metadata.shape_xyz,
            tile_candidates=tile_candidates,
        )
        final_offsets, final_starts, final_ends = _replace_intervals(
            column_count,
            interval_offsets,
            interval_starts,
            interval_ends,
            overrides,
        )

        dense = None
        if "dense" in outputs:
            packed = kernels.pack_dense(
                final_offsets,
                final_starts,
                final_ends,
                nx,
                ny,
                nz,
                4 * _require_numba().get_num_threads(),
            )
            dense = DenseGrid(metadata=metadata, packed_bits=packed)

        sparse = None
        if "sparse" in outputs:
            brick_coords, brick_words = kernels.pack_sparse(
                final_offsets, final_starts, final_ends, nx, ny, nz, BRICK_SIZE
            )
            sparse = SparseBrickGrid(
                metadata=metadata,
                brick_size=BRICK_SIZE,
                brick_coords=brick_coords,
                brick_words=brick_words,
            )

        diagnostics = VoxelizationDiagnostics(
            backend=self.name,
            semantics_version=SEMANTICS_VERSION,
            float32_columns=column_count - int(flagged.size),
            float32_uncertain=int(flagged.size),
            float64_resolved=float64_resolved,
            exact_resolved=exact_resolved,
            unresolved_columns=0,
            uncertainty_reasons=_reason_counts(uncertainty),
        )
        return BackendResult(dense=dense, sparse=sparse, diagnostics=diagnostics)


def cpu_available() -> tuple[bool, str | None]:
    try:
        import numba  # noqa: F401
    except ImportError:
        return False, "Numba is not installed; install vvox[cpu]"
    return True, None


def _require_numba():
    try:
        import numba
    except ImportError as exc:
        raise MissingDependencyError(
            "The CPU backend requires Numba; install it with 'pip install vvox[cpu]'"
        ) from exc
    return numba


def _build_tile_candidates(
    triangles: np.ndarray, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bin triangles into 16 x 16 column tiles for the robust column resolver.

    Returns CSR offsets per tile, triangle IDs in ascending order within each
    tile, and the number of tiles along X.
    """
    tile_nx = (nx + TILE_SIZE - 1) // TILE_SIZE
    tile_ny = (ny + TILE_SIZE - 1) // TILE_SIZE
    offsets, triangle_ids = _numba_kernels().bin_triangles(
        triangles, tile_nx, tile_ny, TILE_SIZE
    )
    return offsets, triangle_ids, tile_nx


# A work item covers up to this many projected column centers of one triangle,
# so a few large faces still spread across threads.
_ITEM_COLUMNS = 4096


def _collect_column_events(kernels, triangles: np.ndarray, nx: int, ny: int):
    """Evaluate each triangle at the column centers inside its projected box.

    A column center outside a triangle's closed projected bounding box can be
    neither inside the triangle nor on its boundary, so skipping it changes no
    crossing. Events are grouped by column and sorted by depth, then by
    triangle index, which is the order the interval sweep expects.
    """

    column_count = nx * ny
    items = kernels.triangle_work_items(triangles, nx, ny, _ITEM_COLUMNS)
    item_count = items.shape[0]
    hit_counts = np.zeros(item_count, dtype=np.int64)
    flag_counts = np.zeros(item_count, dtype=np.int64)
    kernels.count_item_events(triangles, items, nx, hit_counts, flag_counts)
    hit_starts = np.zeros(item_count + 1, dtype=np.int64)
    np.cumsum(hit_counts, out=hit_starts[1:])
    flag_starts = np.zeros(item_count + 1, dtype=np.int64)
    np.cumsum(flag_counts, out=flag_starts[1:])
    event_columns = np.empty(int(hit_starts[-1]), dtype=np.int32)
    event_depths = np.empty(int(hit_starts[-1]), dtype=np.float32)
    event_signs = np.empty(int(hit_starts[-1]), dtype=np.int8)
    event_errors = np.empty(int(hit_starts[-1]), dtype=np.float32)
    flag_columns = np.empty(int(flag_starts[-1]), dtype=np.int32)
    flag_reasons = np.empty(int(flag_starts[-1]), dtype=np.uint32)
    kernels.write_item_events(
        triangles,
        items,
        nx,
        hit_starts,
        flag_starts,
        event_columns,
        event_depths,
        event_signs,
        event_errors,
        flag_columns,
        flag_reasons,
    )
    hit_offsets, depths, contributions, depth_errors, uncertainty = (
        kernels.group_column_events(
            column_count,
            event_columns,
            event_depths,
            event_signs,
            event_errors,
            flag_columns,
            flag_reasons,
        )
    )
    kernels.sort_column_events(hit_offsets, depths, contributions, depth_errors)
    return hit_offsets, depths, contributions, depth_errors, uncertainty


def _replace_intervals(
    column_count: int,
    offsets: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    overrides: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not overrides:
        return offsets, starts, ends
    columns, replacement_offsets, replacement_starts, replacement_ends = pack_overrides(
        overrides
    )
    original_counts = np.diff(offsets)
    counts = original_counts.copy()
    counts[columns] = np.diff(replacement_offsets)
    final_offsets = np.empty(column_count + 1, dtype=np.int64)
    final_offsets[0] = 0
    np.cumsum(counts, out=final_offsets[1:])
    final_starts = np.empty(int(final_offsets[-1]), dtype=np.int32)
    final_ends = np.empty(int(final_offsets[-1]), dtype=np.int32)
    replaced = np.zeros(column_count, dtype=bool)
    replaced[columns] = True
    keep = np.repeat(~replaced, original_counts)
    insert = np.repeat(replaced, counts)
    final_starts[~insert], final_ends[~insert] = starts[keep], ends[keep]
    final_starts[insert], final_ends[insert] = replacement_starts, replacement_ends
    return final_offsets, final_starts, final_ends


def _reason_counts(flags: np.ndarray) -> tuple[tuple[str, int], ...]:
    counts: list[tuple[str, int]] = []
    for reason in UncertaintyReason:
        if reason == UncertaintyReason.NONE:
            continue
        count = int(np.count_nonzero(flags & np.uint32(reason)))
        if count:
            counts.append((reason.name.lower(), count))
    return tuple(counts)


@lru_cache(maxsize=1)
def _numba_kernels():
    _require_numba()
    from vvox.backends import _cpu_numba

    return _cpu_numba
