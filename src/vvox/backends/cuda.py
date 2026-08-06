from __future__ import annotations

import numpy as np

from vvox.backend import (
    estimate_device_bytes,
    get_cupy,
    get_raw_module,
    launch_1d,
    use_device,
)
from vvox.backends.base import BackendResult
from vvox.robust import resolve_columns_robustly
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


class CudaBackend:
    name = "cuda"

    def __init__(self, device: int = 0) -> None:
        self.device = int(device)

    def estimate_memory_bytes(
        self,
        shape_xyz: tuple[int, int, int],
        triangle_count: int,
        outputs: tuple[str, ...],
    ) -> int:
        return estimate_device_bytes(
            shape_xyz,
            triangle_count,
            include_dense="dense" in outputs,
            include_sparse="sparse" in outputs,
            brick_size=BRICK_SIZE,
        )

    def voxelize(
        self,
        triangles_voxel: np.ndarray,
        metadata: GridMetadata,
        outputs: tuple[str, ...],
    ) -> BackendResult:
        cp = get_cupy()
        with use_device(cp, self.device):
            return _voxelize_gpu(cp, triangles_voxel, metadata, outputs)


def _voxelize_gpu(
    cp,
    triangles_voxel: np.ndarray,
    metadata: GridMetadata,
    outputs: tuple[str, ...],
) -> BackendResult:
    module = get_raw_module(cp)
    emit_triangle_tiles = module.get_function("emit_triangle_tiles")
    count_events = module.get_function("count_column_events_v2")
    write_events = module.get_function("write_column_events_v2")
    mark_uncertainty = module.get_function("mark_column_event_uncertainty_v2")
    fill_dense = module.get_function("fill_dense_v2")
    mark_active_bricks = module.get_function("mark_active_bricks_v2")
    fill_sparse_bricks = module.get_function("fill_sparse_bricks_v2")
    fill_dense_overrides = module.get_function("fill_dense_overrides_v2")
    mark_override_bricks = module.get_function("mark_override_bricks_v2")
    fill_sparse_overrides = module.get_function("fill_sparse_overrides_v2")

    triangles_host = np.ascontiguousarray(triangles_voxel, dtype=np.float32)
    triangles = cp.asarray(triangles_host.reshape((-1, 9)), dtype=cp.float32)
    nx, ny, nz = metadata.shape_xyz
    triangle_count = int(triangles.shape[0])
    tile_grid_x = (nx + TILE_SIZE - 1) // TILE_SIZE
    tile_grid_y = (ny + TILE_SIZE - 1) // TILE_SIZE
    tile_count = tile_grid_x * tile_grid_y
    column_count = nx * ny

    tile_min, tile_max = _triangle_tile_bounds(cp, triangles, tile_grid_x, tile_grid_y)
    tile_span = cp.maximum(tile_max - tile_min + 1, 0).astype(cp.int64)
    tile_emit_counts = tile_span[:, 0] * tile_span[:, 1]
    total_tile_refs = int(tile_emit_counts.sum().item()) if triangle_count else 0
    tile_emit_offsets = cp.zeros(triangle_count, dtype=cp.int64)
    if triangle_count > 1:
        tile_emit_offsets[1:] = cp.cumsum(tile_emit_counts[:-1], dtype=cp.int64)

    tile_ids = cp.empty(total_tile_refs, dtype=cp.int32)
    triangle_ids = cp.empty(total_tile_refs, dtype=cp.int32)
    launch_1d(
        emit_triangle_tiles,
        triangle_count,
        (
            cp.ascontiguousarray(tile_min[:, 0]),
            cp.ascontiguousarray(tile_max[:, 0]),
            cp.ascontiguousarray(tile_min[:, 1]),
            cp.ascontiguousarray(tile_max[:, 1]),
            np.int32(tile_grid_x),
            tile_emit_offsets,
            tile_ids,
            triangle_ids,
            np.int32(triangle_count),
        ),
    )
    if total_tile_refs:
        order = cp.lexsort(cp.stack((triangle_ids, tile_ids)))
        tile_ids = tile_ids[order]
        triangle_ids = triangle_ids[order]
        tile_histogram = cp.bincount(tile_ids, minlength=tile_count).astype(
            cp.int64, copy=False
        )
    else:
        tile_histogram = cp.zeros(tile_count, dtype=cp.int64)
    tile_offsets = cp.zeros(tile_count + 1, dtype=cp.int64)
    tile_offsets[1:] = cp.cumsum(tile_histogram, dtype=cp.int64)

    columns = cp.arange(column_count, dtype=cp.int32)
    column_tile_ids = ((columns % nx) // TILE_SIZE) + tile_grid_x * (
        (columns // nx) // TILE_SIZE
    )
    column_tile_ids = column_tile_ids.astype(cp.int32, copy=False)
    triangles_flat = triangles.reshape(-1)
    hit_counts = cp.zeros(column_count, dtype=cp.int64)
    uncertainty = cp.zeros(column_count, dtype=cp.uint32)
    launch_1d(
        count_events,
        column_count,
        (
            triangles_flat,
            triangle_ids,
            tile_offsets,
            np.int32(nx),
            column_tile_ids,
            hit_counts,
            uncertainty,
            np.int32(column_count),
        ),
    )
    hit_offsets = cp.zeros(column_count + 1, dtype=cp.int64)
    hit_offsets[1:] = cp.cumsum(hit_counts, dtype=cp.int64)
    total_hits = int(hit_offsets[-1].item())
    depths = cp.empty(total_hits, dtype=cp.float32)
    contributions = cp.empty(total_hits, dtype=cp.int8)
    hit_columns = cp.empty(total_hits, dtype=cp.int32)
    hit_triangle_ids = cp.empty(total_hits, dtype=cp.int32)
    depth_errors = cp.empty(total_hits, dtype=cp.float32)
    launch_1d(
        write_events,
        column_count,
        (
            triangles_flat,
            triangle_ids,
            tile_offsets,
            np.int32(nx),
            column_tile_ids,
            hit_offsets,
            depths,
            contributions,
            hit_columns,
            hit_triangle_ids,
            depth_errors,
            np.int32(column_count),
        ),
    )
    if total_hits:
        order = cp.lexsort(cp.stack((hit_triangle_ids, depths, hit_columns)))
        depths = cp.ascontiguousarray(depths[order])
        contributions = cp.ascontiguousarray(contributions[order])
        depth_errors = cp.ascontiguousarray(depth_errors[order])
    launch_1d(
        mark_uncertainty,
        column_count,
        (
            hit_offsets,
            depths,
            contributions,
            depth_errors,
            uncertainty,
            np.int32(column_count),
        ),
    )

    uncertainty_host = cp.asnumpy(uncertainty)
    flagged = np.flatnonzero(uncertainty_host).astype(np.int32)
    candidate_map = _candidate_map(
        cp, flagged, tile_offsets, triangle_ids, column_tile_ids
    )
    overrides, float64_resolved, exact_resolved = resolve_columns_robustly(
        triangles_host, flagged, metadata.shape_xyz, candidate_map
    )
    override_buffers = tuple(
        cp.asarray(values) for values in _pack_overrides(overrides)
    )
    dense = (
        _make_dense(
            cp,
            fill_dense,
            fill_dense_overrides,
            depths,
            contributions,
            hit_offsets,
            uncertainty,
            metadata,
            column_count,
            override_buffers,
        )
        if "dense" in outputs
        else None
    )
    sparse = (
        _make_sparse(
            cp,
            mark_active_bricks,
            fill_sparse_bricks,
            mark_override_bricks,
            fill_sparse_overrides,
            depths,
            contributions,
            hit_offsets,
            uncertainty,
            metadata,
            column_count,
            override_buffers,
        )
        if "sparse" in outputs
        else None
    )
    diagnostics = VoxelizationDiagnostics(
        backend="cuda",
        semantics_version=SEMANTICS_VERSION,
        float32_columns=column_count - int(flagged.size),
        float32_uncertain=int(flagged.size),
        float64_resolved=float64_resolved,
        exact_resolved=exact_resolved,
        unresolved_columns=0,
        uncertainty_reasons=_reason_counts(uncertainty_host),
    )
    return BackendResult(dense=dense, sparse=sparse, diagnostics=diagnostics)


def _triangle_tile_bounds(cp, triangles, tile_grid_x: int, tile_grid_y: int):
    projected = triangles.reshape((-1, 3, 3))[:, :, :2]
    tile_min = cp.floor(cp.min(projected, axis=1) / TILE_SIZE).astype(cp.int32)
    tile_max = cp.floor(cp.max(projected, axis=1) / TILE_SIZE).astype(cp.int32)
    tile_min[:, 0] = cp.clip(tile_min[:, 0], 0, tile_grid_x - 1)
    tile_min[:, 1] = cp.clip(tile_min[:, 1], 0, tile_grid_y - 1)
    tile_max[:, 0] = cp.clip(tile_max[:, 0], 0, tile_grid_x - 1)
    tile_max[:, 1] = cp.clip(tile_max[:, 1], 0, tile_grid_y - 1)
    return tile_min, tile_max


def _make_dense(
    cp,
    kernel,
    override_kernel,
    depths,
    contributions,
    hit_offsets,
    uncertainty,
    metadata,
    column_count,
    override_buffers,
):
    nx, ny, nz = metadata.shape_xyz
    words = cp.zeros((metadata.voxel_count + 63) // 64, dtype=cp.uint64)
    launch_1d(
        kernel,
        column_count,
        (
            depths,
            contributions,
            hit_offsets,
            uncertainty,
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            words,
            np.int32(column_count),
        ),
    )
    override_columns, override_offsets, override_starts, override_ends = (
        override_buffers
    )
    override_count = int(override_columns.size)
    launch_1d(
        override_kernel,
        override_count,
        (
            override_columns,
            override_offsets,
            override_starts,
            override_ends,
            np.int32(nx),
            np.int32(ny),
            words,
            np.int32(override_count),
        ),
    )
    return DenseGrid(metadata=metadata, packed_bits=cp.asnumpy(words))


def _make_sparse(
    cp,
    mark_kernel,
    fill_kernel,
    mark_override_kernel,
    fill_override_kernel,
    depths,
    contributions,
    hit_offsets,
    uncertainty,
    metadata,
    column_count,
    override_buffers,
):
    nx, ny, nz = metadata.shape_xyz
    brick_nx = (nx + BRICK_SIZE - 1) // BRICK_SIZE
    brick_ny = (ny + BRICK_SIZE - 1) // BRICK_SIZE
    brick_nz = (nz + BRICK_SIZE - 1) // BRICK_SIZE
    total_bricks = brick_nx * brick_ny * brick_nz
    active_words = cp.zeros((total_bricks + 63) // 64, dtype=cp.uint64)
    launch_1d(
        mark_kernel,
        column_count,
        (
            depths,
            contributions,
            hit_offsets,
            uncertainty,
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(BRICK_SIZE),
            np.int32(brick_nx),
            np.int32(brick_ny),
            active_words,
            np.int32(column_count),
        ),
    )
    override_columns, override_offsets, override_starts, override_ends = (
        override_buffers
    )
    override_count = int(override_columns.size)
    launch_1d(
        mark_override_kernel,
        override_count,
        (
            override_columns,
            override_offsets,
            override_starts,
            override_ends,
            np.int32(nx),
            np.int32(BRICK_SIZE),
            np.int32(brick_nx),
            np.int32(brick_ny),
            active_words,
            np.int32(override_count),
        ),
    )
    active_mask = cp.unpackbits(active_words.view(cp.uint8), bitorder="little")[
        :total_bricks
    ]
    active_linear = cp.flatnonzero(active_mask).astype(cp.int32)
    active_count = int(active_linear.size)
    index_map = cp.full(total_bricks, -1, dtype=cp.int32)
    if active_count:
        index_map[active_linear] = cp.arange(active_count, dtype=cp.int32)
    brick_words = cp.zeros((active_count, 8), dtype=cp.uint64)
    launch_1d(
        fill_kernel,
        column_count,
        (
            depths,
            contributions,
            hit_offsets,
            uncertainty,
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(BRICK_SIZE),
            np.int32(brick_nx),
            np.int32(brick_ny),
            index_map,
            brick_words.reshape(-1),
            np.int32(column_count),
        ),
    )
    launch_1d(
        fill_override_kernel,
        override_count,
        (
            override_columns,
            override_offsets,
            override_starts,
            override_ends,
            np.int32(nx),
            np.int32(BRICK_SIZE),
            np.int32(brick_nx),
            np.int32(brick_ny),
            index_map,
            brick_words.reshape(-1),
            np.int32(override_count),
        ),
    )
    active_linear_host = cp.asnumpy(active_linear)
    coords = np.empty((active_count, 3), dtype=np.int32)
    if active_count:
        coords[:, 0] = active_linear_host % brick_nx
        coords[:, 1] = (active_linear_host // brick_nx) % brick_ny
        coords[:, 2] = active_linear_host // (brick_nx * brick_ny)
    return SparseBrickGrid(
        metadata=metadata,
        brick_size=BRICK_SIZE,
        brick_coords=coords,
        brick_words=cp.asnumpy(brick_words),
    )


def _pack_overrides(
    overrides: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack resolved columns into deterministic CSR arrays for CUDA kernels."""

    columns = np.asarray(sorted(overrides), dtype=np.int32)
    offsets = np.zeros(len(columns) + 1, dtype=np.int64)
    for index, column in enumerate(columns):
        offsets[index + 1] = offsets[index] + len(overrides[int(column)])

    starts = np.empty(int(offsets[-1]), dtype=np.int32)
    ends = np.empty(int(offsets[-1]), dtype=np.int32)
    for index, column in enumerate(columns):
        intervals = overrides[int(column)]
        if not intervals:
            continue
        begin = int(offsets[index])
        end = int(offsets[index + 1])
        values = np.asarray(intervals, dtype=np.int32)
        starts[begin:end] = values[:, 0]
        ends[begin:end] = values[:, 1]
    return columns, offsets, starts, ends


def _reason_counts(flags: np.ndarray) -> tuple[tuple[str, int], ...]:
    counts: list[tuple[str, int]] = []
    for reason in UncertaintyReason:
        if reason == UncertaintyReason.NONE:
            continue
        count = int(np.count_nonzero(flags & np.uint32(reason)))
        if count:
            counts.append((reason.name.lower(), count))
    return tuple(counts)


def _candidate_map(
    cp, columns, tile_offsets, triangle_ids, column_tile_ids
) -> dict[int, np.ndarray]:
    if not len(columns):
        return {}
    offsets_host = cp.asnumpy(tile_offsets)
    triangle_ids_host = cp.asnumpy(triangle_ids)
    selected_tiles = cp.asnumpy(column_tile_ids[cp.asarray(columns)])
    candidates: dict[int, np.ndarray] = {}
    for value, tile_value in zip(columns, selected_tiles):
        column = int(value)
        tile = int(tile_value)
        begin = int(offsets_host[tile])
        end = int(offsets_host[tile + 1])
        candidates[column] = triangle_ids_host[begin:end]
    return candidates
