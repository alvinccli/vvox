"""Numba kernels for the CPU backend.

Importing this module requires Numba. The kernels are module-level functions
so that Numba's on-disk cache serves them in a new process: a cached function
that captures another compiled function in a closure gets a new cache key in
every process and is compiled again.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from vvox.semantics import UncertaintyReason

_PROJECTED_AREA = np.uint32(int(UncertaintyReason.PROJECTED_AREA))
_CROSSING_DEPTH = np.uint32(int(UncertaintyReason.CROSSING_DEPTH))
_CROSSING_ORDER = np.uint32(int(UncertaintyReason.CROSSING_ORDER))
_COINCIDENT_CROSSING = np.uint32(int(UncertaintyReason.COINCIDENT_CROSSING))
_WINDING_STATE = np.uint32(int(UncertaintyReason.WINDING_STATE))
_OUT_OF_RANGE = np.uint32(int(UncertaintyReason.OUT_OF_RANGE))


@njit(cache=True)
def tile_bounds(triangles, tile_nx, tile_ny, tile_size):
    """Inclusive tile ranges ``(x0, x1, y0, y1)`` of each projected triangle.

    An empty range has its first tile after its last. Dividing a float32
    coordinate by the power-of-two tile size is exact.
    """
    bounds = np.empty((triangles.shape[0], 4), dtype=np.int64)
    size = np.float32(tile_size)
    for index in range(triangles.shape[0]):
        t = triangles[index]
        for axis in range(2):
            limit = tile_nx if axis == 0 else tile_ny
            if np.isnan(t[0, axis]) or np.isnan(t[1, axis]) or np.isnan(t[2, axis]):
                bounds[index, 2 * axis] = 0
                bounds[index, 2 * axis + 1] = -1
                continue
            low = min(t[0, axis], t[1, axis], t[2, axis])
            high = max(t[0, axis], t[1, axis], t[2, axis])
            first = min(max(np.floor(low / size), 0.0), np.float64(limit))
            last = min(max(np.floor(high / size), -1.0), np.float64(limit - 1))
            bounds[index, 2 * axis] = int(first)
            bounds[index, 2 * axis + 1] = int(last)
    return bounds


@njit(cache=True)
def bin_triangles(triangles, tile_nx, tile_ny, tile_size):
    """CSR lists of the triangles whose projected bounds touch each tile.

    Triangle IDs are in ascending order within each tile.
    """
    bounds = tile_bounds(triangles, tile_nx, tile_ny, tile_size)
    counts = np.zeros(tile_nx * tile_ny, dtype=np.int64)
    for index in range(bounds.shape[0]):
        for y in range(bounds[index, 2], bounds[index, 3] + 1):
            for x in range(bounds[index, 0], bounds[index, 1] + 1):
                counts[y * tile_nx + x] += 1

    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    offsets[1:] = np.cumsum(counts)
    cursors = offsets[:-1].copy()
    ids = np.empty(offsets[-1], dtype=np.int32)
    for index in range(bounds.shape[0]):
        for y in range(bounds[index, 2], bounds[index, 3] + 1):
            for x in range(bounds[index, 0], bounds[index, 1] + 1):
                tile = y * tile_nx + x
                ids[cursors[tile]] = index
                cursors[tile] += 1
    return offsets, ids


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
    exact = (np.float64(bx) - np.float64(ax)) * (np.float64(py) - np.float64(ay)) - (
        np.float64(by) - np.float64(ay)
    ) * (np.float64(px) - np.float64(ax))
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
                return False, zero, np.int8(0), _PROJECTED_AREA, zero
            return False, zero, np.int8(0), np.uint32(0), zero
        return False, zero, np.int8(0), _PROJECTED_AREA, zero
    if abs(area) <= area_bound:
        return False, zero, np.int8(0), _PROJECTED_AREA, zero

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
        return False, zero, np.int8(0), _OUT_OF_RANGE, zero
    depth_scale = abs(w0 * z0) + abs(w1 * z1) + abs(w2 * z2) + abs(depth)
    if depth_scale < one:
        depth_scale = one
    area_margin = area - area_bound
    if area_margin <= zero:
        return False, zero, np.int8(0), _PROJECTED_AREA, zero
    condition_bound = area_bound / area_margin
    depth_bound = (gamma24 + np.float32(4.0) * condition_bound) * depth_scale
    nearest_center = np.floor(depth) + half
    if abs(depth - nearest_center) <= depth_bound:
        return False, zero, np.int8(0), _CROSSING_DEPTH, zero
    return True, depth, contribution, np.uint32(0), depth_bound


@njit(cache=True)
def triangle_work_items(triangles, nx, ny, item_columns):
    # Column (x, y) samples (x + 0.5, y + 0.5). The float32 bounds and the
    # half-integer centers compare exactly in float64.
    count = triangles.shape[0]
    windows = np.empty((count, 4), dtype=np.int64)
    item_rows = np.zeros(count, dtype=np.int64)
    total = 0
    last_x = np.float64(nx - 1)
    last_y = np.float64(ny - 1)
    for index in range(count):
        t = triangles[index]
        min_x = np.float64(min(t[0, 0], t[1, 0], t[2, 0]))
        max_x = np.float64(max(t[0, 0], t[1, 0], t[2, 0]))
        min_y = np.float64(min(t[0, 1], t[1, 1], t[2, 1]))
        max_y = np.float64(max(t[0, 1], t[1, 1], t[2, 1]))
        first_x = max(np.ceil(min_x - 0.5), 0.0)
        final_x = min(np.floor(max_x - 0.5), last_x)
        first_y = max(np.ceil(min_y - 0.5), 0.0)
        final_y = min(np.floor(max_y - 0.5), last_y)
        # Comparisons with NaN are false, so a NaN bound leaves no window.
        if not (first_x <= final_x and first_y <= final_y):
            continue
        x0 = int(first_x)
        x1 = int(final_x)
        y0 = int(first_y)
        y1 = int(final_y)
        windows[index, 0] = x0
        windows[index, 1] = x1
        windows[index, 2] = y0
        windows[index, 3] = y1
        rows = max(1, item_columns // (x1 - x0 + 1))
        item_rows[index] = rows
        total += (y1 - y0 + rows) // rows
    items = np.empty((total, 5), dtype=np.int64)
    output = 0
    for index in range(count):
        rows = item_rows[index]
        if rows == 0:
            continue
        y = windows[index, 2]
        while y <= windows[index, 3]:
            items[output, 0] = index
            items[output, 1] = windows[index, 0]
            items[output, 2] = windows[index, 1]
            items[output, 3] = y
            items[output, 4] = min(y + rows - 1, windows[index, 3])
            output += 1
            y += rows
    return items


@njit(parallel=True, cache=True, fastmath=False)
def count_item_events(triangles, items, nx, hit_counts, flag_counts):
    for item in prange(items.shape[0]):
        triangle = triangles[items[item, 0]]
        hits = 0
        flags = 0
        for y in range(items[item, 3], items[item, 4] + 1):
            py = np.float32(y) + np.float32(0.5)
            for x in range(items[item, 1], items[item, 2] + 1):
                px = np.float32(x) + np.float32(0.5)
                hit, _depth, _sign, reason, _error = evaluate(triangle, px, py)
                if hit:
                    hits += 1
                elif reason != 0:
                    flags += 1
        hit_counts[item] = hits
        flag_counts[item] = flags


@njit(parallel=True, cache=True, fastmath=False)
def write_item_events(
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
):
    for item in prange(items.shape[0]):
        triangle = triangles[items[item, 0]]
        hit_output = hit_starts[item]
        flag_output = flag_starts[item]
        for y in range(items[item, 3], items[item, 4] + 1):
            py = np.float32(y) + np.float32(0.5)
            for x in range(items[item, 1], items[item, 2] + 1):
                px = np.float32(x) + np.float32(0.5)
                hit, depth, sign, reason, error = evaluate(triangle, px, py)
                if hit:
                    event_columns[hit_output] = y * nx + x
                    event_depths[hit_output] = depth
                    event_signs[hit_output] = sign
                    event_errors[hit_output] = error
                    hit_output += 1
                elif reason != 0:
                    flag_columns[flag_output] = y * nx + x
                    flag_reasons[flag_output] = reason
                    flag_output += 1


@njit(cache=True)
def group_column_events(
    column_count,
    event_columns,
    event_depths,
    event_signs,
    event_errors,
    flag_columns,
    flag_reasons,
):
    uncertainty = np.zeros(column_count, dtype=np.uint32)
    for index in range(flag_columns.size):
        uncertainty[flag_columns[index]] |= flag_reasons[index]
    hit_offsets = np.zeros(column_count + 1, dtype=np.int64)
    for index in range(event_columns.size):
        hit_offsets[event_columns[index] + 1] += 1
    for column in range(column_count):
        hit_offsets[column + 1] += hit_offsets[column]
    cursor = hit_offsets[:-1].copy()
    depths = np.empty(event_columns.size, dtype=np.float32)
    contributions = np.empty(event_columns.size, dtype=np.int8)
    depth_errors = np.empty(event_columns.size, dtype=np.float32)
    # Events arrive in ascending triangle order, so this counting sort
    # keeps triangle order within each column.
    for index in range(event_columns.size):
        column = event_columns[index]
        slot = cursor[column]
        cursor[column] = slot + 1
        depths[slot] = event_depths[index]
        contributions[slot] = event_signs[index]
        depth_errors[slot] = event_errors[index]
    return hit_offsets, depths, contributions, depth_errors, uncertainty


@njit(parallel=True, cache=True, fastmath=False)
def sort_column_events(hit_offsets, depths, contributions, depth_errors):
    # Stable sort by depth keeps triangle order among equal depths.
    for column in prange(hit_offsets.size - 1):
        begin = hit_offsets[column]
        end = hit_offsets[column + 1]
        if end - begin <= 32:
            for index in range(begin + 1, end):
                depth = depths[index]
                sign = contributions[index]
                error = depth_errors[index]
                cursor = index - 1
                while cursor >= begin and depths[cursor] > depth:
                    depths[cursor + 1] = depths[cursor]
                    contributions[cursor + 1] = contributions[cursor]
                    depth_errors[cursor + 1] = depth_errors[cursor]
                    cursor -= 1
                depths[cursor + 1] = depth
                contributions[cursor + 1] = sign
                depth_errors[cursor + 1] = error
        else:
            order = np.argsort(depths[begin:end], kind="mergesort")
            sorted_depths = depths[begin:end][order]
            sorted_signs = contributions[begin:end][order]
            sorted_errors = depth_errors[begin:end][order]
            depths[begin:end] = sorted_depths
            contributions[begin:end] = sorted_signs
            depth_errors[begin:end] = sorted_errors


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
                    reason |= _COINCIDENT_CROSSING
                elif separation <= depth_errors[index] + depth_errors[index + 1]:
                    reason |= _CROSSING_ORDER
        if winding_delta != 0:
            reason |= _WINDING_STATE
        flags[column] = reason


@njit(inline="always")
def add_run(first, last, run_start, run_end, runs, starts, ends, output, write):
    # Segments arrive in ascending order; join overlapping or touching ones.
    if run_start >= 0 and first <= run_end + 1:
        if last > run_end:
            run_end = last
        return run_start, run_end, runs
    if run_start >= 0:
        if write:
            starts[output + runs] = run_start
            ends[output + runs] = run_end
        runs += 1
    return first, last, runs


@njit(inline="always")
def column_runs(depths, contributions, begin, end, nz, starts, ends, output, write):
    """Occupied z runs of one column from its depth-sorted crossings.

    A center z + 0.5 is occupied when it equals a crossing depth or when
    the winding summed over crossings below it is nonzero. Each group of
    equal depths contributes its own center, if it lies on one, and the
    centers strictly between it and the next group while the winding is
    nonzero. Float32 depths minus 0.5 are exact in float64.
    """
    last_z = np.float64(nz - 1)
    run_start = -1
    run_end = -1
    runs = 0
    winding = 0
    index = begin
    while index < end:
        depth = depths[index]
        delta = 0
        while index < end and depths[index] == depth:
            delta += int(contributions[index])
            index += 1
        lower = np.float64(depth) - 0.5
        below = np.floor(lower)
        if below == lower and lower >= 0.0 and lower <= last_z:
            center = int(lower)
            run_start, run_end, runs = add_run(
                center, center, run_start, run_end, runs, starts, ends, output, write
            )
        winding += delta
        if winding != 0:
            first = below + 1.0
            last = last_z
            if index < end:
                last = min(np.ceil(np.float64(depths[index]) - 0.5) - 1.0, last_z)
            first = max(first, 0.0)
            if first <= last:
                run_start, run_end, runs = add_run(
                    int(first),
                    int(last),
                    run_start,
                    run_end,
                    runs,
                    starts,
                    ends,
                    output,
                    write,
                )
    if run_start >= 0:
        if write:
            starts[output + runs] = run_start
            ends[output + runs] = run_end
        runs += 1
    return runs


@njit(parallel=True, cache=True, fastmath=False)
def count_intervals(hit_offsets, depths, contributions, flags, nz, counts):
    unused = np.empty(0, dtype=np.int32)
    for column in prange(counts.size):
        if flags[column] != 0:
            counts[column] = 0
            continue
        counts[column] = column_runs(
            depths,
            contributions,
            hit_offsets[column],
            hit_offsets[column + 1],
            nz,
            unused,
            unused,
            0,
            False,
        )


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
        column_runs(
            depths,
            contributions,
            hit_offsets[column],
            hit_offsets[column + 1],
            nz,
            starts,
            ends,
            interval_offsets[column],
            True,
        )


@njit(parallel=True, cache=True, fastmath=False)
def pack_dense(offsets, starts, ends, nx, ny, nz, chunk_count):
    # Each chunk of z planes covers a contiguous range of voxel indices and
    # writes its interior words in order. The first and last words of a
    # chunk may be shared with a neighbour; they are merged afterwards.
    plane = nx * ny
    words = np.zeros((plane * nz + 63) // 64, dtype=np.uint64)
    chunk_count = max(1, min(nz, chunk_count))
    edge_words = np.zeros((chunk_count, 2), dtype=np.uint64)
    edge_index = np.zeros((chunk_count, 2), dtype=np.int64)
    for chunk in prange(chunk_count):
        z0 = chunk * nz // chunk_count
        z1 = (chunk + 1) * nz // chunk_count
        first_word = (plane * z0) >> 6
        last_word = (plane * z1 - 1) >> 6
        edge_index[chunk, 0] = first_word
        edge_index[chunk, 1] = last_word
        cursor = offsets[:-1].copy()
        for column in range(plane):
            while cursor[column] < offsets[column + 1] and ends[cursor[column]] < z0:
                cursor[column] += 1
        current = first_word
        value = np.uint64(0)
        for z in range(z0, z1):
            base = plane * z
            for column in range(plane):
                slot = cursor[column]
                if slot >= offsets[column + 1]:
                    continue
                if ends[slot] < z:
                    slot += 1
                    cursor[column] = slot
                    if slot >= offsets[column + 1]:
                        continue
                if starts[slot] > z:
                    continue
                linear = base + column
                word = linear >> 6
                if word != current:
                    if current == first_word:
                        edge_words[chunk, 0] |= value
                    elif current == last_word:
                        edge_words[chunk, 1] |= value
                    else:
                        words[current] = value
                    current = word
                    value = np.uint64(0)
                value |= np.uint64(1) << np.uint64(linear & 63)
        if current == first_word:
            edge_words[chunk, 0] |= value
        elif current == last_word:
            edge_words[chunk, 1] |= value
        else:
            words[current] = value
    for chunk in range(chunk_count):
        words[edge_index[chunk, 0]] |= edge_words[chunk, 0]
        words[edge_index[chunk, 1]] |= edge_words[chunk, 1]
    return words


@njit(parallel=True, cache=True, fastmath=False)
def pack_sparse(offsets, starts, ends, nx, ny, nz, brick_size):
    brick_nx = (nx + brick_size - 1) // brick_size
    brick_ny = (ny + brick_size - 1) // brick_size
    brick_nz = (nz + brick_size - 1) // brick_size
    brick_columns = brick_nx * brick_ny
    total_bricks = brick_columns * brick_nz
    # Brick (bx, by, bz) has linear index bx + brick_nx * (by + brick_ny * bz).
    # Every brick belongs to one XY brick column, so threads that each take
    # whole brick columns never write the same brick.
    active = np.zeros(total_bricks, dtype=np.uint8)
    for brick_column in prange(brick_columns):
        bx = brick_column % brick_nx
        by = brick_column // brick_nx
        for y in range(by * brick_size, min((by + 1) * brick_size, ny)):
            for x in range(bx * brick_size, min((bx + 1) * brick_size, nx)):
                column = y * nx + x
                for interval in range(offsets[column], offsets[column + 1]):
                    bz0 = starts[interval] // brick_size
                    bz1 = ends[interval] // brick_size
                    for bz in range(bz0, bz1 + 1):
                        active[brick_column + brick_columns * bz] = 1

    active_count = 0
    index_map = np.full(total_bricks, -1, dtype=np.int32)
    for linear in range(total_bricks):
        if active[linear]:
            index_map[linear] = active_count
            active_count += 1
    coords = np.empty((active_count, 3), dtype=np.int32)
    words = np.zeros((active_count, 8), dtype=np.uint64)
    for linear in prange(total_bricks):
        output = index_map[linear]
        if output >= 0:
            coords[output, 0] = linear % brick_nx
            coords[output, 1] = (linear // brick_nx) % brick_ny
            coords[output, 2] = linear // brick_columns

    for brick_column in prange(brick_columns):
        bx = brick_column % brick_nx
        by = brick_column // brick_nx
        for y in range(by * brick_size, min((by + 1) * brick_size, ny)):
            local_y = y - by * brick_size
            for x in range(bx * brick_size, min((bx + 1) * brick_size, nx)):
                local_x = x - bx * brick_size
                column = y * nx + x
                for interval in range(offsets[column], offsets[column + 1]):
                    for z in range(starts[interval], ends[interval] + 1):
                        bz = z // brick_size
                        brick_index = index_map[brick_column + brick_columns * bz]
                        local_z = z - bz * brick_size
                        bit = local_x + brick_size * (local_y + brick_size * local_z)
                        words[brick_index, bit >> 6] |= np.uint64(1) << np.uint64(
                            bit & 63
                        )
    return coords, words
