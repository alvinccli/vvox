"""Numba kernel for the float64 stage of the robust column resolver.

Importing this module requires Numba; ``vvox.robust`` falls back to Python
without it. The kernel and its helpers are module-level functions so that
Numba's on-disk cache serves them in a new process.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from vvox.semantics import UncertaintyReason

_PROJECTED_AREA = np.uint32(int(UncertaintyReason.PROJECTED_AREA))
_CROSSING_DEPTH = np.uint32(int(UncertaintyReason.CROSSING_DEPTH))
_WINDING_STATE = np.uint32(int(UncertaintyReason.WINDING_STATE))
_OUT_OF_RANGE = np.uint32(int(UncertaintyReason.OUT_OF_RANGE))


@njit(inline="always")
def orient64(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


@njit(inline="always")
def top_left64(ax, ay, bx, by):
    dy = by - ay
    dx = bx - ax
    return dy > 0.0 or (dy == 0.0 and dx < 0.0)


@njit(inline="always")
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


@njit(parallel=True, cache=True, fastmath=False)
def resolve_batch(triangles32, columns, begins, ends, candidate_ids, nx, nz):
    occupancy = np.zeros((len(columns), nz), dtype=np.uint8)
    residuals = np.zeros(len(columns), dtype=np.uint32)
    eps = np.finfo(np.float64).eps
    gamma8 = (8.0 * eps) / (1.0 - 8.0 * eps)
    gamma24 = (24.0 * eps) / (1.0 - 24.0 * eps)
    for row in prange(len(columns)):
        column = int(columns[row])
        px = float(column % nx) + 0.5
        py = float(column // nx) + 0.5
        begin = begins[row]
        end = ends[row]
        depths = np.empty(end - begin, dtype=np.float64)
        contributions = np.empty(end - begin, dtype=np.int8)
        hit_count = 0
        reason = np.uint32(0)
        for slot in range(begin, end):
            source = triangles32[candidate_ids[slot]]
            # A center outside the closed projected box can be neither inside
            # nor on the triangle, even when its projection is degenerate.
            if (
                px < min(source[0, 0], source[1, 0], source[2, 0])
                or px > max(source[0, 0], source[1, 0], source[2, 0])
                or py < min(source[0, 1], source[1, 1], source[2, 1])
                or py > max(source[0, 1], source[1, 1], source[2, 1])
            ):
                continue
            triangle = source.astype(np.float64)
            x0, y0, z0 = triangle[0, 0], triangle[0, 1], triangle[0, 2]
            x1, y1, z1 = triangle[1, 0], triangle[1, 1], triangle[1, 2]
            x2, y2, z2 = triangle[2, 0], triangle[2, 1], triangle[2, 2]
            area = orient64(x0, y0, x1, y1, x2, y2)
            if area == 0.0:
                if on_degenerate64(triangle, px, py, gamma8):
                    reason |= _PROJECTED_AREA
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
                reason |= _OUT_OF_RANGE
                continue
            scale = max(
                abs(w0 * z0) + abs(w1 * z1) + abs(w2 * z2) + abs(depth),
                1.0,
            )
            nearest = np.floor(depth) + 0.5
            if abs(depth - nearest) <= gamma24 * scale:
                reason |= _CROSSING_DEPTH
                continue
            depths[hit_count] = depth
            contributions[hit_count] = contribution
            hit_count += 1
        if reason != 0:
            residuals[row] = reason
            continue
        order = np.argsort(depths[:hit_count])
        total = 0
        for index in range(hit_count):
            total += int(contributions[order[index]])
        # Accepted depths are each proved to lie on one side of every
        # center, so crossing order cannot change the occupancy.
        if total != 0:
            reason |= _WINDING_STATE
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
