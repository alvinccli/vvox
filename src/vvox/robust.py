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
    remain valid top-left decisions. A depth not proved to lie strictly
    between two voxel centers, a projection that may touch the column, or an
    unbalanced column is sent to the rational evaluator. The order of accepted
    crossings is not needed: each lies on a known side of every center.
    """

    triangles = np.asarray(triangles_voxel, dtype=np.float32)
    ids = range(len(triangles)) if triangle_ids is None else triangle_ids
    px = float(x) + 0.5
    py = float(y) + 0.5
    eps = np.finfo(np.float64).eps
    gamma_8 = (8.0 * eps) / (1.0 - 8.0 * eps)
    gamma_24 = (24.0 * eps) / (1.0 - 24.0 * eps)
    events: list[tuple[float, int]] = []
    reasons = UncertaintyReason.NONE

    for triangle_id in ids:
        triangle = triangles[int(triangle_id)].astype(np.float64, copy=False)
        # A center outside the closed projected box can be neither inside nor
        # on the triangle, even when its projection is degenerate.
        lower = triangle[:, :2].min(axis=0)
        upper = triangle[:, :2].max(axis=0)
        if px < lower[0] or px > upper[0] or py < lower[1] or py > upper[1]:
            continue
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

    if reasons != UncertaintyReason.NONE:
        return [], reasons
    # Every accepted depth is proved to lie strictly on one side of each
    # voxel center, so the winding at every center is known even where the
    # order of nearby or equal crossings is not. Only an unbalanced column
    # needs the exact evaluator.
    if sum(contribution for _depth, contribution in events) != 0:
        return [], UncertaintyReason.WINDING_STATE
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
        run_bounds, run_starts, run_ends = _runs_by_row(occupancy)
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
            first, last = run_bounds[row], run_bounds[row + 1]
            intervals = list(zip(run_starts[first:last], run_ends[first:last]))
        if residual:
            intervals = exact_column_intervals(triangles_voxel, x, y, nz, triangle_ids)
            exact_resolved += 1
        else:
            float64_resolved += 1
        resolved[column] = intervals
    return resolved, float64_resolved, exact_resolved


def _runs_by_row(
    occupancy: np.ndarray, block_elements: int = 1 << 24
) -> tuple[list[int], list[int], list[int]]:
    """Occupied z runs of every row of a ``(rows, nz)`` occupancy array.

    Returns per-row offsets into the inclusive run starts and ends. A row with
    a residual flag has no occupied entries and so no runs.
    """
    rows, depth = occupancy.shape
    bounds = np.zeros(rows + 1, dtype=np.int64)
    starts: list[int] = []
    ends: list[int] = []
    # Bound the temporary arrays for very many flagged columns.
    step = max(1, block_elements // (depth + 2))
    for begin in range(0, rows, step):
        block = occupancy[begin : begin + step]
        padded = np.zeros((len(block), depth + 2), dtype=np.int8)
        padded[:, 1:-1] = block != 0
        change = np.diff(padded, axis=1)
        # Row-major order keeps each row's rises and falls in step.
        start_rows, block_starts = np.nonzero(change > 0)
        _end_rows, block_ends = np.nonzero(change < 0)
        bounds[begin + 1 : begin + len(block) + 1] = len(starts) + np.searchsorted(
            start_rows, np.arange(1, len(block) + 1)
        )
        starts.extend(block_starts.tolist())
        ends.extend((block_ends - 1).tolist())
    return bounds.tolist(), starts, ends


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
        from vvox._robust_numba import resolve_batch
    except ImportError:
        return None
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
