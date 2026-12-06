"""Numba kernels for mesh inspection.

Importing this module requires Numba; ``vvox.mesh`` uses NumPy without it.
Counts match the NumPy path exactly. The signed volume sums the same per-face
terms in face order, so it can differ from the NumPy sum in the last bits. The
kernels are module-level functions so that Numba's on-disk cache serves them
in a new process.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Groups this size or smaller are sorted or compared directly.
_SMALL = 16


@njit(inline="always")
def edge_table(faces, vertex_count):
    """Undirected edges sorted by (low, high), with use and forward counts."""
    face_count = faces.shape[0]
    starts = np.zeros(vertex_count + 1, dtype=np.int64)
    for face in range(face_count):
        for corner in range(3):
            a = faces[face, corner]
            b = faces[face, (corner + 1) % 3]
            starts[min(a, b) + 1] += 1
    for vertex in range(vertex_count):
        starts[vertex + 1] += starts[vertex]
    cursor = starts[:-1].copy()
    highs = np.empty(3 * face_count, dtype=np.int64)
    forward = np.empty(3 * face_count, dtype=np.int64)
    for face in range(face_count):
        for corner in range(3):
            a = faces[face, corner]
            b = faces[face, (corner + 1) % 3]
            low = min(a, b)
            slot = cursor[low]
            cursor[low] = slot + 1
            highs[slot] = max(a, b)
            forward[slot] = 1 if a < b else 0

    out_low = np.empty(3 * face_count, dtype=np.int64)
    out_high = np.empty(3 * face_count, dtype=np.int64)
    out_count = np.empty(3 * face_count, dtype=np.int64)
    out_forward = np.empty(3 * face_count, dtype=np.int64)
    edges = 0
    for vertex in range(vertex_count):
        begin = starts[vertex]
        end = starts[vertex + 1]
        if end - begin <= _SMALL:
            for index in range(begin + 1, end):
                high = highs[index]
                direction = forward[index]
                slot = index - 1
                while slot >= begin and highs[slot] > high:
                    highs[slot + 1] = highs[slot]
                    forward[slot + 1] = forward[slot]
                    slot -= 1
                highs[slot + 1] = high
                forward[slot + 1] = direction
        else:
            order = np.argsort(highs[begin:end])
            sorted_highs = highs[begin:end][order]
            sorted_forward = forward[begin:end][order]
            highs[begin:end] = sorted_highs
            forward[begin:end] = sorted_forward
        index = begin
        while index < end:
            high = highs[index]
            uses = 0
            forward_uses = 0
            while index < end and highs[index] == high:
                uses += 1
                forward_uses += forward[index]
                index += 1
            out_low[edges] = vertex
            out_high[edges] = high
            out_count[edges] = uses
            out_forward[edges] = forward_uses
            edges += 1
    return (
        out_low[:edges].copy(),
        out_high[:edges].copy(),
        out_count[:edges].copy(),
        out_forward[:edges].copy(),
    )


@njit(inline="always")
def find(parent, vertex):
    while parent[vertex] != vertex:
        parent[vertex] = parent[parent[vertex]]
        vertex = parent[vertex]
    return vertex


@njit(inline="always")
def component_count(faces, vertex_count):
    parent = np.arange(vertex_count)
    used = np.zeros(vertex_count, dtype=np.bool_)
    for face in range(faces.shape[0]):
        a = faces[face, 0]
        used[a] = True
        root_a = find(parent, a)
        for corner in range(1, 3):
            b = faces[face, corner]
            used[b] = True
            root_b = find(parent, b)
            if root_a != root_b:
                if root_a < root_b:
                    parent[root_b] = root_a
                else:
                    parent[root_a] = root_b
                    root_a = root_b
    count = 0
    for vertex in range(vertex_count):
        if used[vertex] and find(parent, vertex) == vertex:
            count += 1
    return count


@njit(cache=True, fastmath=False)
def face_measures(vertices, faces, origin):
    """Degenerate-face count and signed volume about ``origin``."""
    threshold = 64 * np.finfo(np.float64).eps
    degenerate = 0
    volume = 0.0
    for face in range(faces.shape[0]):
        a = vertices[faces[face, 0]]
        b = vertices[faces[face, 1]]
        c = vertices[faces[face, 2]]
        ux = b[0] - a[0]
        uy = b[1] - a[1]
        uz = b[2] - a[2]
        vx = c[0] - a[0]
        vy = c[1] - a[1]
        vz = c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        scale = 0.0
        for axis in range(3):
            span = max(a[axis], b[axis], c[axis]) - min(a[axis], b[axis], c[axis])
            if span > scale:
                scale = span
        size = max(abs(nx), abs(ny), abs(nz))
        if size <= threshold * scale * scale:
            degenerate += 1
        volume += (
            (a[0] - origin[0]) * nx + (a[1] - origin[1]) * ny + (a[2] - origin[2]) * nz
        )
    return degenerate, volume / 6


@njit(inline="always")
def duplicate_face_count(faces, vertex_count):
    """Faces whose corner set repeats an earlier face, in either direction."""
    face_count = faces.shape[0]
    starts = np.zeros(vertex_count + 1, dtype=np.int64)
    for face in range(face_count):
        starts[min(faces[face, 0], faces[face, 1], faces[face, 2]) + 1] += 1
    for vertex in range(vertex_count):
        starts[vertex + 1] += starts[vertex]
    cursor = starts[:-1].copy()
    middle = np.empty(face_count, dtype=np.int64)
    high = np.empty(face_count, dtype=np.int64)
    for face in range(face_count):
        a = faces[face, 0]
        b = faces[face, 1]
        c = faces[face, 2]
        low = min(a, b, c)
        top = max(a, b, c)
        slot = cursor[low]
        cursor[low] = slot + 1
        middle[slot] = a + b + c - low - top
        high[slot] = top
    duplicates = 0
    for vertex in range(vertex_count):
        begin = starts[vertex]
        end = starts[vertex + 1]
        if end - begin <= _SMALL:
            for index in range(begin + 1, end):
                for other in range(begin, index):
                    if middle[other] == middle[index] and high[other] == high[index]:
                        duplicates += 1
                        break
        else:
            keys = np.sort(middle[begin:end] * vertex_count + high[begin:end])
            for index in range(1, keys.size):
                if keys[index] == keys[index - 1]:
                    duplicates += 1
    return duplicates


@njit(cache=True)
def topology(faces, vertex_count):
    """Component count, edge table and duplicate-face count in one call."""
    low, high, counts, forward = edge_table(faces, vertex_count)
    return (
        component_count(faces, vertex_count),
        low,
        high,
        counts,
        forward,
        duplicate_face_count(faces, vertex_count),
    )
