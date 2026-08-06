from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import trimesh

from vvox import voxelize_mesh


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the voxelizer on a generated box mesh."
    )
    parser.add_argument("--pitch", type=float, default=0.05)
    parser.add_argument("--outputs", type=str, default="dense,sparse")
    parser.add_argument("--extent", type=float, default=10.0)
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outputs = tuple(part.strip() for part in args.outputs.split(",") if part.strip())

    with tempfile.TemporaryDirectory() as tmp_dir:
        mesh_path = Path(tmp_dir) / "benchmark_box.stl"
        mesh = trimesh.creation.box(extents=(args.extent, args.extent, args.extent))
        mesh.export(mesh_path)

        start = time.perf_counter()
        result = voxelize_mesh(
            mesh_path,
            pitch=args.pitch,
            outputs=outputs,
            backend=args.backend,
            device=args.device,
        )
        cold_elapsed = time.perf_counter() - start
        for _ in range(max(args.warmup - 1, 0)):
            result = voxelize_mesh(
                mesh_path,
                pitch=args.pitch,
                outputs=outputs,
                backend=args.backend,
                device=args.device,
            )
        timings = []
        for _ in range(max(args.repeats, 1)):
            start = time.perf_counter()
            result = voxelize_mesh(
                mesh_path,
                pitch=args.pitch,
                outputs=outputs,
                backend=args.backend,
                device=args.device,
            )
            timings.append(time.perf_counter() - start)

        dense_voxels = result.metadata.voxel_count if result.dense is not None else 0
        sparse_bricks = (
            0 if result.sparse is None else int(result.sparse.brick_coords.shape[0])
        )
        diagnostics = result.diagnostics
        print(f"backend={diagnostics.backend}")
        print(f"semantics_version={diagnostics.semantics_version}")
        print(f"cold_elapsed_s={cold_elapsed:.6f}")
        print(f"steady_median_s={statistics.median(timings):.6f}")
        print(f"steady_min_s={min(timings):.6f}")
        print(f"steady_max_s={max(timings):.6f}")
        print(f"dense_voxels={dense_voxels}")
        print(f"sparse_bricks={sparse_bricks}")
        print(f"float32_columns={diagnostics.float32_columns}")
        print(f"float32_uncertain={diagnostics.float32_uncertain}")
        print(f"float64_resolved={diagnostics.float64_resolved}")
        print(f"exact_resolved={diagnostics.exact_resolved}")


if __name__ == "__main__":
    main()
