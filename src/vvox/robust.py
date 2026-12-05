from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from functools import lru_cache
from itertools import chain
from math import ceil, floor

import numpy as np

from vvox.semantics import UncertaintyReason

Interval = tuple[int, int]


def orient2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def edge_is_top_left(ax: float, ay: float, bx: float, by: float) -> bool:
    dy = by - ay
    dx = bx - ax
    return dy > 0.0 or (dy == 0.0 and dx < 0.0)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted(intervals)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + 1:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def intervals_from_float_events(
    events: Iterable[tuple[float, int]], nz: int
) -> list[Interval]:
    """Convert certain floating-point crossing events into occupied z runs."""

    ordered = sorted(events, key=lambda event: event[0])
    if not ordered:
        return []
    groups: list[tuple[float, int]] = []
    for depth, contribution in ordered:
        if groups and depth == groups[-1][0]:
            groups[-1] = (depth, groups[-1][1] + contribution)
        else:
            groups.append((depth, contribution))

    intervals: list[Interval] = []
    winding = 0
    for index, (depth, contribution) in enumerate(groups):
        boundary_index = int(round(depth - 0.5))
        if 0 <= boundary_index < nz and depth == float(boundary_index) + 0.5:
            intervals.append((boundary_index, boundary_index))

        winding += contribution
        if winding == 0 or index + 1 == len(groups):
            continue
        next_depth = groups[index + 1][0]
        start = ceil(depth - 0.5)
        end = floor(next_depth - 0.5)
        if end >= 0 and start < nz and end >= start:
            intervals.append((max(start, 0), min(end, nz - 1)))
    return merge_intervals(intervals)


def column_intervals_float64(
    triangles_voxel: np.ndarray,
    x: int,
    y: int,
    nz: int,
    triangle_ids: np.ndarray | None = None,
) -> tuple[list[Interval], UncertaintyReason]:
    """Resolve one column in float64, returning exact-only residual reasons.

    Inputs are canonical float32 voxel coordinates. The error filters are based
    on the standard gamma-n model for round-to-nearest arithmetic. Exact zeros
    remain valid top-left decisions; values whose sign or ordering is not proved
    are sent to the rational evaluator.
    """

    triangles = np.asarray(triangles_voxel, dtype=np.float32)
    ids = range(len(triangles)) if triangle_ids is None else triangle_ids
    px = float(x) + 0.5
    py = float(y) + 0.5
    eps = np.finfo(np.float64).eps
    gamma_8 = (8.0 * eps) / (1.0 - 8.0 * eps)
    gamma_24 = (24.0 * eps) / (1.0 - 24.0 * eps)
    events: list[tuple[float, int]] = []
    depth_errors: list[float] = []
    reasons = UncertaintyReason.NONE

    for triangle_id in ids:
        triangle = triangles[int(triangle_id)].astype(np.float64, copy=False)
        x0, y0, z0 = triangle[0]
        x1, y1, z1 = triangle[1]
        x2, y2, z2 = triangle[2]
        area = orient2d(x0, y0, x1, y1, x2, y2)
        # Differences and products of canonical float32 values fit in the
        # float64 significand here, so the orientation sign and equality are
        # exact. Float64 filtering is therefore decisive for these predicates.
        if area == 0.0:
            if _point_on_degenerate_projection_float(triangle[:, :2], px, py, gamma_8):
                reasons |= UncertaintyReason.PROJECTED_AREA
            continue

        contribution = 1 if area > 0.0 else -1
        if area < 0.0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
            z1, z2 = z2, z1
            area = -area

        edges = (
            (x0, y0, x1, y1),
            (x1, y1, x2, y2),
            (x2, y2, x0, y0),
        )
        inside = True
        for ax, ay, bx, by in edges:
            edge = orient2d(ax, ay, bx, by, px, py)
            accepted = edge > 0.0 or (edge == 0.0 and edge_is_top_left(ax, ay, bx, by))
            inside = inside and accepted
        if not inside:
            continue

        w0 = orient2d(px, py, x1, y1, x2, y2) / area
        w1 = orient2d(px, py, x2, y2, x0, y0) / area
        w2 = 1.0 - w0 - w1
        depth = w0 * z0 + w1 * z1 + w2 * z2
        if not np.isfinite(depth):
            reasons |= UncertaintyReason.OUT_OF_RANGE
            continue
        depth_scale = abs(w0 * z0) + abs(w1 * z1) + abs(w2 * z2) + abs(depth)
        depth_bound = gamma_24 * max(depth_scale, 1.0)
        nearest_center = round(depth - 0.5) + 0.5
        if abs(depth - nearest_center) <= depth_bound:
            reasons |= UncertaintyReason.CROSSING_DEPTH
            continue
        events.append((depth, contribution))
        depth_errors.append(depth_bound)

    if reasons != UncertaintyReason.NONE:
        return [], reasons

    order = sorted(range(len(events)), key=lambda index: events[index][0])
    for left_index, right_index in zip(order, order[1:]):
        left = events[left_index][0]
        right = events[right_index][0]
        separation = right - left
        bound = depth_errors[left_index] + depth_errors[right_index]
        if separation != 0.0 and separation <= bound:
            reasons |= UncertaintyReason.CROSSING_ORDER
        elif separation == 0.0:
            reasons |= UncertaintyReason.COINCIDENT_CROSSING
    if reasons != UncertaintyReason.NONE:
        return [], reasons
    return intervals_from_float_events(events, nz), reasons


def exact_column_intervals(
    triangles_voxel: np.ndarray,
    x: int,
    y: int,
    nz: int,
    triangle_ids: np.ndarray | None = None,
) -> list[Interval]:
    """Evaluate one +Z ray using exact rationals of canonical float32 inputs."""

    triangles = np.asarray(triangles_voxel, dtype=np.float32)
    px = Fraction(2 * int(x) + 1, 2)
    py = Fraction(2 * int(y) + 1, 2)
    events: list[tuple[Fraction, int]] = []
    boundary_intervals: list[Interval] = []

    candidates = (
        triangles
        if triangle_ids is None
        else triangles[np.asarray(triangle_ids, dtype=np.intp)]
    )
    # Inclusive bounds retain vertical faces, projected points and edge hits.
    # Compare in float64 to represent the half-integer center on large grids.
    xs, ys = candidates[:, :, 0], candidates[:, :, 1]
    cx, cy = np.float64(float(px)), np.float64(float(py))
    inside = (
        (xs.min(axis=1) <= cx)
        & (xs.max(axis=1) >= cx)
        & (ys.min(axis=1) <= cy)
        & (ys.max(axis=1) >= cy)
    )
    for triangle in candidates[inside]:
        values = [Fraction.from_float(float(value)) for value in triangle.reshape(-1)]
        x0, y0, z0, x1, y1, z1, x2, y2, z2 = values
        area = _orient2d_exact(x0, y0, x1, y1, x2, y2)
        if area == 0:
            boundary_intervals.extend(
                _degenerate_projection_intervals_exact(
                    (
                        (x0, y0, z0),
                        (x1, y1, z1),
                        (x2, y2, z2),
                    ),
                    px,
                    py,
                    nz,
                )
            )
            continue
        contribution = 1 if area > 0 else -1
        if area < 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
            z1, z2 = z2, z1
            area = -area

        edges = (
            (x0, y0, x1, y1),
            (x1, y1, x2, y2),
            (x2, y2, x0, y0),
        )
        accepted = True
        for ax, ay, bx, by in edges:
            edge = _orient2d_exact(ax, ay, bx, by, px, py)
            if not (
                edge > 0 or (edge == 0 and _edge_is_top_left_exact(ax, ay, bx, by))
            ):
                accepted = False
                break
        if not accepted:
            continue

        w0 = _orient2d_exact(px, py, x1, y1, x2, y2) / area
        w1 = _orient2d_exact(px, py, x2, y2, x0, y0) / area
        w2 = 1 - w0 - w1
        depth = w0 * z0 + w1 * z1 + w2 * z2
        events.append((depth, contribution))

    return merge_intervals(
        (*_intervals_from_exact_events(events, nz), *boundary_intervals)
    )


def resolve_columns_robustly(
    triangles_voxel: np.ndarray,
    column_indices: Iterable[int],
    shape_xyz: tuple[int, int, int],
    candidate_ids_by_column: dict[int, np.ndarray] | None = None,
    *,
    tile_candidates: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[int, list[Interval]], int, int]:
    """Resolve flagged columns with float64 and then the exact oracle.

    The backends pass tile offsets, sorted triangle IDs, and one tile index
    per flagged column. Columns in a tile share the same candidate storage.
    """

    nx, _ny, nz = shape_xyz
    resolved: dict[int, list[Interval]] = {}
    float64_resolved = 0
    exact_resolved = 0
    columns = (
        np.asarray(column_indices, dtype=np.int32)
        if isinstance(column_indices, np.ndarray)
        else np.fromiter(column_indices, dtype=np.int32)
    )
    if not len(columns):
        return resolved, float64_resolved, exact_resolved

    if tile_candidates is not None:
        offsets, ids, tiles = tile_candidates
        begins, ends = offsets[tiles], offsets[tiles + 1]
    elif candidate_ids_by_column is None:
        ids = np.arange(len(triangles_voxel), dtype=np.int32)
        begins = np.zeros(len(columns), dtype=np.int64)
        ends = np.full(len(columns), len(ids), dtype=np.int64)
    else:
        arrays = [candidate_ids_by_column[int(column)] for column in columns]
        offsets = np.zeros(len(columns) + 1, dtype=np.int64)
        np.cumsum([len(array) for array in arrays], out=offsets[1:])
        begins, ends = offsets[:-1], offsets[1:]
        ids = np.concatenate(arrays).astype(np.int32, copy=False)

    compiled = _compiled_float64_batch()
    if compiled is not None:
        occupancy, residuals = compiled(
            np.ascontiguousarray(triangles_voxel, dtype=np.float32),
            columns,
            begins,
            ends,
            ids,
            int(nx),
            int(nz),
        )
    for row, column_value in enumerate(columns):
        column = int(column_value)
        triangle_ids = ids[begins[row] : ends[row]]
        x = column % nx
        y = column // nx
        if compiled is None:
            intervals, residual = column_intervals_float64(
                triangles_voxel, x, y, nz, triangle_ids
            )
        else:
            residual = residuals[row]
            intervals = _runs_from_occupancy(occupancy[row]) if residual == 0 else []
        if residual:
            intervals = exact_column_intervals(triangles_voxel, x, y, nz, triangle_ids)
            exact_resolved += 1
        else:
            float64_resolved += 1
        resolved[column] = intervals
    return resolved, float64_resolved, exact_resolved


def _runs_from_occupancy(values: np.ndarray) -> list[Interval]:
    transitions = np.flatnonzero(
        np.diff(values, prepend=np.uint8(0), append=np.uint8(0))
    )
    return list(zip(transitions[::2].tolist(), (transitions[1::2] - 1).tolist()))


def pack_overrides(
    overrides: dict[int, list[Interval]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack resolved columns in ascending order for both backends."""
    ordered = sorted(overrides)
    groups = [overrides[column] for column in ordered]
    offsets = np.zeros(len(groups) + 1, dtype=np.int64)
    np.cumsum([len(group) for group in groups], out=offsets[1:])
    intervals = np.asarray(list(chain.from_iterable(groups)), dtype=np.int32).reshape(
        -1, 2
    )
    starts, ends = np.ascontiguousarray(intervals.T)
    return np.asarray(ordered, dtype=np.int32), offsets, starts, ends


@lru_cache(maxsize=1)
def _compiled_float64_batch():
    try:
        import numba
    except ImportError:
        return None

    projected_flag = np.uint32(int(UncertaintyReason.PROJECTED_AREA))
    depth_flag = np.uint32(int(UncertaintyReason.CROSSING_DEPTH))
    order_flag = np.uint32(int(UncertaintyReason.CROSSING_ORDER))
    coincident_flag = np.uint32(int(UncertaintyReason.COINCIDENT_CROSSING))
    winding_flag = np.uint32(int(UncertaintyReason.WINDING_STATE))
    range_flag = np.uint32(int(UncertaintyReason.OUT_OF_RANGE))

    @numba.njit(inline="always")
    def orient64(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    @numba.njit(inline="always")
    def top_left64(ax, ay, bx, by):
        dy = by - ay
        dx = bx - ax
        return dy > 0.0 or (dy == 0.0 and dx < 0.0)

    @numba.njit(inline="always")
    def on_degenerate64(triangle, px, py, gamma):
        min_x = min(triangle[0, 0], triangle[1, 0], triangle[2, 0])
        max_x = max(triangle[0, 0], triangle[1, 0], triangle[2, 0])
        min_y = min(triangle[0, 1], triangle[1, 1], triangle[2, 1])
        max_y = max(triangle[0, 1], triangle[1, 1], triangle[2, 1])
        scale = max(
            abs(triangle[0, 0]),
            abs(triangle[0, 1]),
            abs(triangle[1, 0]),
            abs(triangle[1, 1]),
            abs(triangle[2, 0]),
            abs(triangle[2, 1]),
            abs(px),
            abs(py),
            1.0,
        )
        bound = gamma * scale * scale
        if px < min_x - bound or px > max_x + bound:
            return False
        if py < min_y - bound or py > max_y + bound:
            return False
        for first, second in ((0, 1), (1, 2), (2, 0)):
            ax = triangle[first, 0]
            ay = triangle[first, 1]
            bx = triangle[second, 0]
            by = triangle[second, 1]
            if ax == bx and ay == by:
                continue
            edge = orient64(ax, ay, bx, by, px, py)
            edge_scale = abs((bx - ax) * (py - ay)) + abs((by - ay) * (px - ax))
            return abs(edge) <= gamma * edge_scale
        return px == triangle[0, 0] and py == triangle[0, 1]

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def resolve_batch(triangles32, columns, begins, ends, candidate_ids, nx, nz):
        occupancy = np.zeros((len(columns), nz), dtype=np.uint8)
        residuals = np.zeros(len(columns), dtype=np.uint32)
        eps = np.finfo(np.float64).eps
        gamma8 = (8.0 * eps) / (1.0 - 8.0 * eps)
        gamma24 = (24.0 * eps) / (1.0 - 24.0 * eps)
        for row in numba.prange(len(columns)):
            column = int(columns[row])
            px = float(column % nx) + 0.5
            py = float(column // nx) + 0.5
            begin = begins[row]
            end = ends[row]
            depths = np.empty(end - begin, dtype=np.float64)
            contributions = np.empty(end - begin, dtype=np.int8)
            errors = np.empty(end - begin, dtype=np.float64)
            hit_count = 0
            reason = np.uint32(0)
            for slot in range(begin, end):
                triangle = triangles32[candidate_ids[slot]].astype(np.float64)
                x0, y0, z0 = triangle[0, 0], triangle[0, 1], triangle[0, 2]
                x1, y1, z1 = triangle[1, 0], triangle[1, 1], triangle[1, 2]
                x2, y2, z2 = triangle[2, 0], triangle[2, 1], triangle[2, 2]
                area = orient64(x0, y0, x1, y1, x2, y2)
                if area == 0.0:
                    if on_degenerate64(triangle, px, py, gamma8):
                        reason |= projected_flag
                    continue
                contribution = np.int8(1) if area > 0.0 else np.int8(-1)
                if area < 0.0:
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
                e0 = orient64(x0, y0, x1, y1, px, py)
                e1 = orient64(x1, y1, x2, y2, px, py)
                e2 = orient64(x2, y2, x0, y0, px, py)
                if not (
                    (e0 > 0.0 or (e0 == 0.0 and top_left64(x0, y0, x1, y1)))
                    and (e1 > 0.0 or (e1 == 0.0 and top_left64(x1, y1, x2, y2)))
                    and (e2 > 0.0 or (e2 == 0.0 and top_left64(x2, y2, x0, y0)))
                ):
                    continue
                w0 = orient64(px, py, x1, y1, x2, y2) / area
                w1 = orient64(px, py, x2, y2, x0, y0) / area
                w2 = 1.0 - w0 - w1
                depth = w0 * z0 + w1 * z1 + w2 * z2
                if not np.isfinite(depth):
                    reason |= range_flag
                    continue
                scale = max(
                    abs(w0 * z0) + abs(w1 * z1) + abs(w2 * z2) + abs(depth),
                    1.0,
                )
                error = gamma24 * scale
                nearest = np.floor(depth) + 0.5
                if abs(depth - nearest) <= error:
                    reason |= depth_flag
                    continue
                depths[hit_count] = depth
                contributions[hit_count] = contribution
                errors[hit_count] = error
                hit_count += 1
            if reason != 0:
                residuals[row] = reason
                continue
            order = np.argsort(depths[:hit_count])
            total = 0
            for index in range(hit_count):
                source = order[index]
                total += int(contributions[source])
                if index + 1 < hit_count:
                    following = order[index + 1]
                    separation = depths[following] - depths[source]
                    if separation == 0.0:
                        reason |= coincident_flag
                    elif separation <= errors[source] + errors[following]:
                        reason |= order_flag
            if total != 0:
                reason |= winding_flag
            if reason != 0:
                residuals[row] = reason
                continue
            winding = 0
            cursor = 0
            for z in range(nz):
                center = float(z) + 0.5
                boundary = False
                while cursor < hit_count and depths[order[cursor]] <= center:
                    depth = depths[order[cursor]]
                    delta = 0
                    while cursor < hit_count and depths[order[cursor]] == depth:
                        delta += int(contributions[order[cursor]])
                        cursor += 1
                    if depth == center:
                        boundary = True
                    winding += delta
                if boundary or winding != 0:
                    occupancy[row, z] = 1
            residuals[row] = reason
        return occupancy, residuals

    return resolve_batch


def exact_grid(
    triangles_voxel: np.ndarray, shape_xyz: tuple[int, int, int]
) -> np.ndarray:
    """Small-grid oracle returning an unpacked z/y/x occupancy array."""

    nx, ny, nz = shape_xyz
    dense = np.zeros((nz, ny, nx), dtype=np.uint8)
    for y in range(ny):
        for x in range(nx):
            for start, end in exact_column_intervals(triangles_voxel, x, y, nz):
                dense[start : end + 1, y, x] = 1
    return dense


def _orient2d_exact(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _edge_is_top_left_exact(ax, ay, bx, by) -> bool:
    dy = by - ay
    dx = bx - ax
    return dy > 0 or (dy == 0 and dx < 0)


def _point_on_degenerate_projection_float(
    projected: np.ndarray, px: float, py: float, gamma: float
) -> bool:
    minimum = projected.min(axis=0)
    maximum = projected.max(axis=0)
    scale = max(float(np.max(np.abs(projected))), abs(px), abs(py), 1.0)
    bound = gamma * scale * scale
    if px < minimum[0] - bound or px > maximum[0] + bound:
        return False
    if py < minimum[1] - bound or py > maximum[1] + bound:
        return False
    for first, second in ((0, 1), (1, 2), (2, 0)):
        ax, ay = projected[first]
        bx, by = projected[second]
        if ax == bx and ay == by:
            continue
        edge = orient2d(ax, ay, bx, by, px, py)
        edge_scale = abs((bx - ax) * (py - ay)) + abs((by - ay) * (px - ax))
        return abs(edge) <= gamma * edge_scale
    return px == projected[0, 0] and py == projected[0, 1]


def _degenerate_projection_intervals_exact(
    vertices: tuple[tuple[Fraction, Fraction, Fraction], ...],
    px: Fraction,
    py: Fraction,
    nz: int,
) -> list[Interval]:
    depths: list[Fraction] = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        ax, ay, az = vertices[first]
        bx, by, bz = vertices[second]
        dx = bx - ax
        dy = by - ay
        if dx == 0 and dy == 0:
            if px == ax and py == ay:
                depths.extend((az, bz))
            continue
        if _orient2d_exact(ax, ay, bx, by, px, py) != 0:
            continue
        if px < min(ax, bx) or px > max(ax, bx):
            continue
        if py < min(ay, by) or py > max(ay, by):
            continue
        parameter = (px - ax) / dx if dx != 0 else (py - ay) / dy
        depths.append(az + parameter * (bz - az))
    if not depths:
        return []
    half = Fraction(1, 2)
    start = _fraction_ceil(min(depths) - half)
    end = _fraction_floor(max(depths) - half)
    if end < 0 or start >= nz or end < start:
        return []
    return [(max(start, 0), min(end, nz - 1))]


def _fraction_floor(value: Fraction) -> int:
    return value.numerator // value.denominator


def _fraction_ceil(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


def _intervals_from_exact_events(
    events: Iterable[tuple[Fraction, int]], nz: int
) -> list[Interval]:
    ordered = sorted(events, key=lambda event: event[0])
    if not ordered:
        return []
    groups: list[tuple[Fraction, int]] = []
    for depth, contribution in ordered:
        if groups and depth == groups[-1][0]:
            groups[-1] = (depth, groups[-1][1] + contribution)
        else:
            groups.append((depth, contribution))

    intervals: list[Interval] = []
    winding = 0
    half = Fraction(1, 2)
    for index, (depth, contribution) in enumerate(groups):
        center_index = depth - half
        if center_index.denominator == 1:
            z_index = center_index.numerator
            if 0 <= z_index < nz:
                intervals.append((z_index, z_index))

        winding += contribution
        if winding == 0 or index + 1 == len(groups):
            continue
        next_depth = groups[index + 1][0]
        start = _fraction_ceil(depth - half)
        end = _fraction_floor(next_depth - half)
        if end >= 0 and start < nz and end >= start:
            intervals.append((max(start, 0), min(end, nz - 1)))
    return merge_intervals(intervals)
