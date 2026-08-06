from __future__ import annotations

from functools import lru_cache
from math import ceil

import numpy as np

from vvox.backends.base import BackendResult
from vvox.errors import MissingDependencyError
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
        tile_offsets, tile_triangle_ids, column_tile_ids = _build_tile_candidates(
            triangles, nx, ny
        )
        column_count = nx * ny

        hit_counts = np.zeros(column_count, dtype=np.int64)
        uncertainty = np.zeros(column_count, dtype=np.uint32)
        kernels["count_events"](
            triangles,
            tile_offsets,
            tile_triangle_ids,
            column_tile_ids,
            nx,
            hit_counts,
            uncertainty,
        )
        hit_offsets = np.empty(column_count + 1, dtype=np.int64)
        hit_offsets[0] = 0
        np.cumsum(hit_counts, out=hit_offsets[1:])
        total_hits = int(hit_offsets[-1])
        depths = np.empty(total_hits, dtype=np.float32)
        contributions = np.empty(total_hits, dtype=np.int8)
        hit_columns = np.empty(total_hits, dtype=np.int32)
        hit_triangle_ids = np.empty(total_hits, dtype=np.int32)
        depth_errors = np.empty(total_hits, dtype=np.float32)
        kernels["write_events"](
            triangles,
            tile_offsets,
            tile_triangle_ids,
            column_tile_ids,
            nx,
            hit_offsets,
            depths,
            contributions,
            hit_columns,
            hit_triangle_ids,
            depth_errors,
        )
        if total_hits:
            order = np.lexsort((hit_triangle_ids, depths, hit_columns))
            depths = np.ascontiguousarray(depths[order])
            contributions = np.ascontiguousarray(contributions[order])
            depth_errors = np.ascontiguousarray(depth_errors[order])
            kernels["mark_event_uncertainty"](
                hit_offsets, depths, contributions, depth_errors, uncertainty
            )

        interval_counts = np.zeros(column_count, dtype=np.int64)
        kernels["count_intervals"](
            hit_offsets, depths, contributions, uncertainty, nz, interval_counts
        )
        interval_offsets = np.empty(column_count + 1, dtype=np.int64)
        interval_offsets[0] = 0
        np.cumsum(interval_counts, out=interval_offsets[1:])
        interval_starts = np.empty(int(interval_offsets[-1]), dtype=np.int32)
        interval_ends = np.empty(int(interval_offsets[-1]), dtype=np.int32)
        kernels["write_intervals"](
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
        candidate_map = _candidate_map(
            flagged, tile_offsets, tile_triangle_ids, column_tile_ids
        )
        overrides, float64_resolved, exact_resolved = resolve_columns_robustly(
            triangles, flagged, metadata.shape_xyz, candidate_map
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
            packed = kernels["pack_dense"](
                final_offsets, final_starts, final_ends, nx, ny, nz
            )
            dense = DenseGrid(metadata=metadata, packed_bits=packed)

        sparse = None
        if "sparse" in outputs:
            brick_coords, brick_words = kernels["pack_sparse"](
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tile_nx = (nx + TILE_SIZE - 1) // TILE_SIZE
    tile_ny = (ny + TILE_SIZE - 1) // TILE_SIZE
    tile_count = tile_nx * tile_ny
    bins: list[list[int]] = [[] for _ in range(tile_count)]
    for triangle_id, triangle in enumerate(triangles):
        projected = triangle[:, :2]
        minimum = np.floor(projected.min(axis=0) / TILE_SIZE).astype(np.int64)
        maximum = np.floor(projected.max(axis=0) / TILE_SIZE).astype(np.int64)
        if maximum[0] < 0 or maximum[1] < 0:
            continue
        if minimum[0] >= tile_nx or minimum[1] >= tile_ny:
            continue
        min_x = max(int(minimum[0]), 0)
        min_y = max(int(minimum[1]), 0)
        max_x = min(int(maximum[0]), tile_nx - 1)
        max_y = min(int(maximum[1]), tile_ny - 1)
        for tile_y in range(min_y, max_y + 1):
            for tile_x in range(min_x, max_x + 1):
                bins[tile_x + tile_nx * tile_y].append(triangle_id)

    offsets = np.zeros(tile_count + 1, dtype=np.int64)
    for index, values in enumerate(bins):
        offsets[index + 1] = offsets[index] + len(values)
    triangle_ids = np.empty(int(offsets[-1]), dtype=np.int32)
    for index, values in enumerate(bins):
        triangle_ids[offsets[index] : offsets[index + 1]] = values

    columns = np.arange(nx * ny, dtype=np.int64)
    x = columns % nx
    y = columns // nx
    column_tile_ids = ((x // TILE_SIZE) + tile_nx * (y // TILE_SIZE)).astype(np.int32)
    return offsets, triangle_ids, column_tile_ids


def _replace_intervals(
    column_count: int,
    offsets: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    overrides: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.diff(offsets).astype(np.int64, copy=True)
    for column, intervals in overrides.items():
        counts[column] = len(intervals)
    final_offsets = np.empty(column_count + 1, dtype=np.int64)
    final_offsets[0] = 0
    np.cumsum(counts, out=final_offsets[1:])
    final_starts = np.empty(int(final_offsets[-1]), dtype=np.int32)
    final_ends = np.empty(int(final_offsets[-1]), dtype=np.int32)
    for column in range(column_count):
        destination = int(final_offsets[column])
        if column in overrides:
            intervals = overrides[column]
            if intervals:
                values = np.asarray(intervals, dtype=np.int32)
                final_starts[destination : destination + len(intervals)] = values[:, 0]
                final_ends[destination : destination + len(intervals)] = values[:, 1]
            continue
        source_begin = int(offsets[column])
        source_end = int(offsets[column + 1])
        count = source_end - source_begin
        final_starts[destination : destination + count] = starts[
            source_begin:source_end
        ]
        final_ends[destination : destination + count] = ends[source_begin:source_end]
    return final_offsets, final_starts, final_ends


def _candidate_map(
    columns: np.ndarray,
    tile_offsets: np.ndarray,
    tile_triangle_ids: np.ndarray,
    column_tile_ids: np.ndarray,
) -> dict[int, np.ndarray]:
    candidates: dict[int, np.ndarray] = {}
    for value in columns:
        column = int(value)
        tile = int(column_tile_ids[column])
        begin = int(tile_offsets[tile])
        end = int(tile_offsets[tile + 1])
        candidates[column] = tile_triangle_ids[begin:end]
    return candidates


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
    numba = _require_numba()
    njit = numba.njit
    prange = numba.prange
    projected_area_flag = np.uint32(int(UncertaintyReason.PROJECTED_AREA))
    depth_flag = np.uint32(int(UncertaintyReason.CROSSING_DEPTH))
    order_flag = np.uint32(int(UncertaintyReason.CROSSING_ORDER))
    coincident_flag = np.uint32(int(UncertaintyReason.COINCIDENT_CROSSING))
    winding_flag = np.uint32(int(UncertaintyReason.WINDING_STATE))
    range_flag = np.uint32(int(UncertaintyReason.OUT_OF_RANGE))

    @njit(inline="always")
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    @njit(inline="always")
    def top_left(ax, ay, bx, by):
        dy = by - ay
        dx = bx - ax
        return dy > np.float32(0.0) or (dy == np.float32(0.0) and dx < np.float32(0.0))

    @njit(inline="always")
    def on_degenerate_projection(x0, y0, x1, y1, x2, y2, px, py, gamma):
        min_x = min(x0, x1, x2)
        max_x = max(x0, x1, x2)
        min_y = min(y0, y1, y2)
        max_y = max(y0, y1, y2)
        scale = max(
            abs(x0),
            abs(y0),
            abs(x1),
            abs(y1),
            abs(x2),
            abs(y2),
            abs(px),
            abs(py),
            np.float32(1.0),
        )
        bound = gamma * scale * scale
        if px < min_x - bound or px > max_x + bound:
            return False
        if py < min_y - bound or py > max_y + bound:
            return False
        if x0 != x1 or y0 != y1:
            edge = orient(x0, y0, x1, y1, px, py)
            edge_scale = abs((x1 - x0) * (py - y0)) + abs((y1 - y0) * (px - x0))
            return abs(edge) <= gamma * edge_scale
        if x1 != x2 or y1 != y2:
            edge = orient(x1, y1, x2, y2, px, py)
            edge_scale = abs((x2 - x1) * (py - y1)) + abs((y2 - y1) * (px - x1))
            return abs(edge) <= gamma * edge_scale
        return px == x0 and py == y0

    @njit(inline="always")
    def edge_accept_refined(value, bound, ax, ay, bx, by, px, py):
        if abs(value) > bound:
            return value > np.float32(0.0)
        exact = (np.float64(bx) - np.float64(ax)) * (
            np.float64(py) - np.float64(ay)
        ) - (np.float64(by) - np.float64(ay)) * (np.float64(px) - np.float64(ax))
        return exact > 0.0 or (exact == 0.0 and top_left(ax, ay, bx, by))

    @njit(inline="always")
    def evaluate(triangle, px, py):
        gamma8 = np.float32(4.768374e-7)
        gamma24 = np.float32(1.4305135e-6)
        zero = np.float32(0.0)
        one = np.float32(1.0)
        half = np.float32(0.5)

        x0, y0, z0 = triangle[0, 0], triangle[0, 1], triangle[0, 2]
        x1, y1, z1 = triangle[1, 0], triangle[1, 1], triangle[1, 2]
        x2, y2, z2 = triangle[2, 0], triangle[2, 1], triangle[2, 2]
        area = orient(x0, y0, x1, y1, x2, y2)
        area_scale = abs((x1 - x0) * (y2 - y0)) + abs((y1 - y0) * (x2 - x0))
        area_bound = gamma8 * area_scale
        if area == zero:
            area64 = (float(x1) - float(x0)) * (float(y2) - float(y0)) - (
                float(y1) - float(y0)
            ) * (float(x2) - float(x0))
            if area64 == 0.0:
                if on_degenerate_projection(x0, y0, x1, y1, x2, y2, px, py, gamma8):
                    return False, zero, np.int8(0), projected_area_flag, zero
                return False, zero, np.int8(0), np.uint32(0), zero
            return False, zero, np.int8(0), projected_area_flag, zero
        if abs(area) <= area_bound:
            return False, zero, np.int8(0), projected_area_flag, zero

        contribution = np.int8(1) if area > zero else np.int8(-1)
        if area < zero:
            temporary = x1
            x1 = x2
            x2 = temporary
            temporary = y1
            y1 = y2
            y2 = temporary
            temporary = z1
            z1 = z2
            z2 = temporary
            area = -area

        e0 = orient(x0, y0, x1, y1, px, py)
        e1 = orient(x1, y1, x2, y2, px, py)
        e2 = orient(x2, y2, x0, y0, px, py)
        b0 = gamma8 * (abs((x1 - x0) * (py - y0)) + abs((y1 - y0) * (px - x0)))
        b1 = gamma8 * (abs((x2 - x1) * (py - y1)) + abs((y2 - y1) * (px - x1)))
        b2 = gamma8 * (abs((x0 - x2) * (py - y2)) + abs((y0 - y2) * (px - x2)))
        if not (
            edge_accept_refined(e0, b0, x0, y0, x1, y1, px, py)
            and edge_accept_refined(e1, b1, x1, y1, x2, y2, px, py)
            and edge_accept_refined(e2, b2, x2, y2, x0, y0, px, py)
        ):
            return False, zero, np.int8(0), np.uint32(0), zero

        w0 = orient(px, py, x1, y1, x2, y2) / area
        w1 = orient(px, py, x2, y2, x0, y0) / area
        w2 = one - w0 - w1
        depth = w0 * z0 + w1 * z1 + w2 * z2
        if not np.isfinite(depth):
            return False, zero, np.int8(0), range_flag, zero
        depth_scale = abs(w0 * z0) + abs(w1 * z1) + abs(w2 * z2) + abs(depth)
        if depth_scale < one:
            depth_scale = one
        area_margin = area - area_bound
        if area_margin <= zero:
            return False, zero, np.int8(0), projected_area_flag, zero
        condition_bound = area_bound / area_margin
        depth_bound = (gamma24 + np.float32(4.0) * condition_bound) * depth_scale
        nearest_center = np.floor(depth) + half
        if abs(depth - nearest_center) <= depth_bound:
            return False, zero, np.int8(0), depth_flag, zero
        return True, depth, contribution, np.uint32(0), depth_bound

    @njit(parallel=True, cache=True, fastmath=False)
    def count_events(
        triangles,
        tile_offsets,
        tile_triangle_ids,
        column_tile_ids,
        nx,
        counts,
        flags,
    ):
        for column in prange(counts.size):
            x = column % nx
            y = column // nx
            px = np.float32(x) + np.float32(0.5)
            py = np.float32(y) + np.float32(0.5)
            tile = column_tile_ids[column]
            count = 0
            reason = np.uint32(0)
            for slot in range(tile_offsets[tile], tile_offsets[tile + 1]):
                triangle_id = tile_triangle_ids[slot]
                hit, _depth, _sign, event_reason, _error = evaluate(
                    triangles[triangle_id], px, py
                )
                reason |= event_reason
                if hit:
                    count += 1
            counts[column] = count
            flags[column] = reason

    @njit(parallel=True, cache=True, fastmath=False)
    def write_events(
        triangles,
        tile_offsets,
        tile_triangle_ids,
        column_tile_ids,
        nx,
        hit_offsets,
        depths,
        contributions,
        hit_columns,
        hit_triangle_ids,
        depth_errors,
    ):
        for column in prange(hit_offsets.size - 1):
            x = column % nx
            y = column // nx
            px = np.float32(x) + np.float32(0.5)
            py = np.float32(y) + np.float32(0.5)
            tile = column_tile_ids[column]
            output = hit_offsets[column]
            for slot in range(tile_offsets[tile], tile_offsets[tile + 1]):
                triangle_id = tile_triangle_ids[slot]
                hit, depth, sign, _event_reason, error = evaluate(
                    triangles[triangle_id], px, py
                )
                if hit:
                    depths[output] = depth
                    contributions[output] = sign
                    hit_columns[output] = column
                    hit_triangle_ids[output] = triangle_id
                    depth_errors[output] = error
                    output += 1

    @njit(parallel=True, cache=True, fastmath=False)
    def mark_event_uncertainty(hit_offsets, depths, contributions, depth_errors, flags):
        for column in prange(flags.size):
            begin = hit_offsets[column]
            end = hit_offsets[column + 1]
            winding_delta = 0
            reason = flags[column]
            if reason != 0:
                continue
            for index in range(begin, end):
                winding_delta += int(contributions[index])
                if index + 1 < end:
                    separation = depths[index + 1] - depths[index]
                    if separation == np.float32(0.0):
                        reason |= coincident_flag
                    elif separation <= depth_errors[index] + depth_errors[index + 1]:
                        reason |= order_flag
            if winding_delta != 0:
                reason |= winding_flag
            flags[column] = reason

    @njit(inline="always")
    def occupied_at(depths, contributions, begin, end, center):
        winding = 0
        boundary = False
        index = begin
        while index < end:
            depth = depths[index]
            delta = 0
            while index < end and depths[index] == depth:
                delta += int(contributions[index])
                index += 1
            if depth < center:
                winding += delta
            elif depth == center:
                boundary = True
                break
            else:
                break
        return boundary or winding != 0

    @njit(parallel=True, cache=True, fastmath=False)
    def count_intervals(hit_offsets, depths, contributions, flags, nz, counts):
        for column in prange(counts.size):
            if flags[column] != 0:
                counts[column] = 0
                continue
            begin = hit_offsets[column]
            end = hit_offsets[column + 1]
            runs = 0
            in_run = False
            for z in range(nz):
                occupied = occupied_at(
                    depths, contributions, begin, end, np.float32(z) + np.float32(0.5)
                )
                if occupied and not in_run:
                    runs += 1
                in_run = occupied
            counts[column] = runs

    @njit(parallel=True, cache=True, fastmath=False)
    def write_intervals(
        hit_offsets,
        depths,
        contributions,
        flags,
        nz,
        interval_offsets,
        starts,
        ends,
    ):
        for column in prange(flags.size):
            if flags[column] != 0:
                continue
            begin = hit_offsets[column]
            end = hit_offsets[column + 1]
            output = interval_offsets[column]
            run_start = -1
            for z in range(nz):
                occupied = occupied_at(
                    depths, contributions, begin, end, np.float32(z) + np.float32(0.5)
                )
                if occupied and run_start < 0:
                    run_start = z
                if run_start >= 0 and (not occupied or z == nz - 1):
                    run_end = z if occupied and z == nz - 1 else z - 1
                    starts[output] = run_start
                    ends[output] = run_end
                    output += 1
                    run_start = -1

    @njit(cache=True, fastmath=False)
    def pack_dense(offsets, starts, ends, nx, ny, nz):
        words = np.zeros((nx * ny * nz + 63) // 64, dtype=np.uint64)
        plane = nx * ny
        for column in range(nx * ny):
            x = column % nx
            y = column // nx
            for interval in range(offsets[column], offsets[column + 1]):
                for z in range(starts[interval], ends[interval] + 1):
                    linear = x + nx * y + plane * z
                    words[linear >> 6] |= np.uint64(1) << np.uint64(linear & 63)
        return words

    @njit(cache=True, fastmath=False)
    def pack_sparse(offsets, starts, ends, nx, ny, nz, brick_size):
        brick_nx = (nx + brick_size - 1) // brick_size
        brick_ny = (ny + brick_size - 1) // brick_size
        brick_nz = (nz + brick_size - 1) // brick_size
        total_bricks = brick_nx * brick_ny * brick_nz
        active = np.zeros(total_bricks, dtype=np.uint8)
        for column in range(nx * ny):
            x = column % nx
            y = column // nx
            bx = x // brick_size
            by = y // brick_size
            for interval in range(offsets[column], offsets[column + 1]):
                bz0 = starts[interval] // brick_size
                bz1 = ends[interval] // brick_size
                for bz in range(bz0, bz1 + 1):
                    active[bx + brick_nx * (by + brick_ny * bz)] = 1

        active_count = 0
        for value in active:
            active_count += int(value)
        coords = np.empty((active_count, 3), dtype=np.int32)
        words = np.zeros((active_count, 8), dtype=np.uint64)
        index_map = np.full(total_bricks, -1, dtype=np.int32)
        output = 0
        for linear in range(total_bricks):
            if active[linear]:
                index_map[linear] = output
                coords[output, 0] = linear % brick_nx
                coords[output, 1] = (linear // brick_nx) % brick_ny
                coords[output, 2] = linear // (brick_nx * brick_ny)
                output += 1

        for column in range(nx * ny):
            x = column % nx
            y = column // nx
            bx = x // brick_size
            by = y // brick_size
            local_x = x % brick_size
            local_y = y % brick_size
            for interval in range(offsets[column], offsets[column + 1]):
                for z in range(starts[interval], ends[interval] + 1):
                    bz = z // brick_size
                    brick_linear = bx + brick_nx * (by + brick_ny * bz)
                    brick_index = index_map[brick_linear]
                    local_z = z % brick_size
                    bit = local_x + brick_size * (local_y + brick_size * local_z)
                    words[brick_index, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
        return coords, words

    return {
        "count_events": count_events,
        "write_events": write_events,
        "mark_event_uncertainty": mark_event_uncertainty,
        "count_intervals": count_intervals,
        "write_intervals": write_intervals,
        "pack_dense": pack_dense,
        "pack_sparse": pack_sparse,
    }
