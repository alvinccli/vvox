from __future__ import annotations

import argparse
import hashlib
import statistics
import tempfile
import time
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import trimesh

from vvox import prepare_mesh, voxelize_mesh


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the public voxelization API on a generated mesh."
    )
    parser.add_argument("--pitch", type=float, default=0.05)
    parser.add_argument("--outputs", type=str, default="dense,sparse")
    parser.add_argument("--shape", choices=("box", "torus", "gyroid"), default="box")
    parser.add_argument(
        "--extent", type=float, default=10.0, help="Cube side or outer torus diameter."
    )
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="Prepare the in-memory mesh once before timing. The default times STL input.",
    )
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    return parser


def generate_gyroid(extent: float) -> trimesh.Trimesh:
    """Triangulate a three-period sheet gyroid clipped to a cube."""
    cells_per_side = 64
    # Sample half a cell beyond each face to close the sheet at the cube walls.
    center = (cells_per_side + 1) / 2
    axis = (np.arange(cells_per_side + 2) - center) * (2 / cells_per_side)
    x, y, z = np.ix_(axis, axis, axis)
    frequency = 3 * np.pi
    # Center the cube on an open channel so the clipped sheet is connected.
    phase = frequency * axis + np.pi / 4
    u, v, w = np.ix_(phase, phase, phase)
    gyroid = np.sin(u) * np.cos(v) + np.sin(v) * np.cos(w) + np.sin(w) * np.cos(u)
    cube = np.maximum(np.maximum(abs(x), abs(y)), abs(z)) - 1
    # Give the sheet and cube fields similar slopes where their boundaries meet.
    field = np.maximum((abs(gyroid) - 0.4) / (1.5 * frequency), cube)

    # Surface nets place one vertex in each cell crossed by the solid boundary.
    inside = field < 0
    windows = np.lib.stride_tricks.sliding_window_view(inside, (2, 2, 2))
    active = windows.any(axis=(-3, -2, -1)) & ~windows.all(axis=(-3, -2, -1))
    cells = np.argwhere(active)
    corners = np.array(list(product((0, 1), repeat=3)))
    samples = field[tuple((cells[:, None, :] + corners).transpose(2, 0, 1))]
    distances = np.abs(corners[:, None, :] - corners).sum(axis=2)
    start, end = np.nonzero(np.triu(distances == 1, k=1))
    a, b = samples[:, start], samples[:, end]
    crossed = (a < 0) != (b < 0)
    fraction = np.divide(a, a - b, out=np.zeros_like(a), where=crossed)
    crossings = corners[start] + fraction[:, :, None] * (corners[end] - corners[start])
    vertices = (
        cells + (crossings * crossed[:, :, None]).sum(1) / crossed.sum(1)[:, None]
    )
    vertices = (vertices - center) * (extent / cells_per_side)

    # Each sign-changing edge joins four cells. Wind their two triangles outward.
    index = np.full(active.shape, -1, dtype=np.intp)
    index[active] = np.arange(len(cells))
    axes = np.eye(3, dtype=int)
    faces = []
    for dim in range(3):
        edges = np.argwhere(np.diff(inside, axis=dim))
        first, second = axes[(dim + 1) % 3], axes[(dim + 2) % 3]
        offsets = np.array([[0, 0, 0], -first, -first - second, -second])
        neighbors = edges[:, None, :] + offsets
        quads = index[tuple(neighbors.transpose(2, 0, 1))]
        reverse = ~inside[tuple(edges.T)]
        quads[reverse] = quads[reverse, ::-1]
        faces.extend((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=False)


def generate_mesh(shape: str, extent: float) -> trimesh.Trimesh:
    if shape == "gyroid":
        return generate_gyroid(extent)
    if shape == "torus":
        return trimesh.creation.torus(
            major_radius=7 * extent / 16,
            minor_radius=extent / 16,
            major_sections=128,
            minor_sections=32,
        )
    return trimesh.creation.box(extents=(extent, extent, extent))


def main() -> None:
    args = build_parser().parse_args()
    outputs = tuple(part.strip() for part in args.outputs.split(",") if part.strip())

    with tempfile.TemporaryDirectory() as tmp_dir:
        mesh = generate_mesh(args.shape, args.extent)
        if args.prepared:
            source = prepare_mesh(mesh)
        else:
            source = Path(tmp_dir) / f"benchmark_{args.shape}.stl"
            mesh.export(source)

        voxelize = partial(
            voxelize_mesh,
            source,
            pitch=args.pitch,
            outputs=outputs,
            backend=args.backend,
            device=args.device,
        )
        start = time.perf_counter()
        result = voxelize()
        cold_elapsed = time.perf_counter() - start
        for _ in range(max(args.warmup - 1, 0)):
            voxelize()
        timings = []
        for _ in range(max(args.repeats, 1)):
            start = time.perf_counter()
            result = voxelize()
            timings.append(time.perf_counter() - start)

        dense_voxels = result.metadata.voxel_count if result.dense is not None else 0
        sparse_bricks = (
            0 if result.sparse is None else int(result.sparse.brick_coords.shape[0])
        )
        diagnostics = result.diagnostics
        print(f"backend={diagnostics.backend}")
        print(f"shape={args.shape}")
        print(f"input={'prepared' if args.prepared else 'stl'}")
        print(f"triangles={len(mesh.faces)}")
        print(f"grid_xyz={result.metadata.shape_xyz}")
        print(f"semantics_version={diagnostics.semantics_version}")
        print(f"cold_elapsed_s={cold_elapsed:.6f}")
        print(f"steady_median_s={statistics.median(timings):.6f}")
        print(f"steady_min_s={min(timings):.6f}")
        print(f"steady_max_s={max(timings):.6f}")
        print(f"dense_voxels={dense_voxels}")
        print(f"sparse_bricks={sparse_bricks}")
        packed = (
            result.dense.packed_bits
            if result.dense is not None
            else result.sparse.brick_words
        )
        print(f"occupied_voxels={sum(int(word).bit_count() for word in packed.flat)}")
        if result.dense is not None:
            dense = result.dense.packed_bits
            dense_hash = hashlib.sha256(np.ascontiguousarray(dense))
            print(f"packed_dense_bytes={dense.nbytes}")
            print(f"dense_sha256={dense_hash.hexdigest()}")
        if result.sparse is not None:
            coords, words = result.sparse.brick_coords, result.sparse.brick_words
            sparse_hash = hashlib.sha256(np.ascontiguousarray(coords))
            sparse_hash.update(np.ascontiguousarray(words))
            print(f"sparse_bytes={coords.nbytes + words.nbytes}")
            print(f"sparse_sha256={sparse_hash.hexdigest()}")
        print(f"float32_columns={diagnostics.float32_columns}")
        print(f"float32_uncertain={diagnostics.float32_uncertain}")
        print(f"float64_resolved={diagnostics.float64_resolved}")
        print(f"exact_resolved={diagnostics.exact_resolved}")


if __name__ == "__main__":
    main()
