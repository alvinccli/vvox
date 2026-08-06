from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vvox.types import DenseGrid, SparseBrickGrid, VoxelizationResult


def write_result(result: VoxelizationResult, out_dir: str | Path) -> None:
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "shape_xyz": list(result.metadata.shape_xyz),
        "origin_xyz": list(result.metadata.origin_xyz),
        "pitch": result.metadata.pitch,
        "padding_voxels": result.metadata.padding_voxels,
    }
    if result.repair_report is not None:
        payload["mesh_repair"] = result.repair_report.to_dict()
    if result.diagnostics is not None and result.diagnostics.has_details:
        payload["voxelization_diagnostics"] = result.diagnostics.to_dict()

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if result.dense is not None:
        write_dense_grid(result.dense, output_dir / "dense.npz")
    if result.sparse is not None:
        write_sparse_grid(result.sparse, output_dir / "sparse_bricks.npz")


def write_dense_grid(grid: DenseGrid, path: str | Path) -> None:
    np.savez_compressed(
        Path(path),
        shape_xyz=np.asarray(grid.metadata.shape_xyz, dtype=np.int32),
        origin_xyz=np.asarray(grid.metadata.origin_xyz, dtype=np.float32),
        pitch=np.float32(grid.metadata.pitch),
        padding_voxels=np.int32(grid.metadata.padding_voxels),
        packed_bits=grid.packed_bits.astype(np.uint64, copy=False),
    )


def write_sparse_grid(grid: SparseBrickGrid, path: str | Path) -> None:
    np.savez_compressed(
        Path(path),
        shape_xyz=np.asarray(grid.metadata.shape_xyz, dtype=np.int32),
        origin_xyz=np.asarray(grid.metadata.origin_xyz, dtype=np.float32),
        pitch=np.float32(grid.metadata.pitch),
        padding_voxels=np.int32(grid.metadata.padding_voxels),
        brick_size=np.int32(grid.brick_size),
        brick_coords=grid.brick_coords.astype(np.int32, copy=False),
        brick_words=grid.brick_words.astype(np.uint64, copy=False),
    )
