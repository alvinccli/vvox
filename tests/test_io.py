import json
from pathlib import Path

import numpy as np

from vvox.io import write_result
from vvox.types import (
    DenseGrid,
    GridMetadata,
    MeshInspection,
    MeshRepairAction,
    MeshRepairReport,
    VoxelizationDiagnostics,
    VoxelizationResult,
)


def test_write_result_creates_metadata_dense_file_and_repair_report():
    metadata = GridMetadata(
        shape_xyz=(2, 2, 2), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=1
    )
    dense = DenseGrid(metadata=metadata, packed_bits=np.array([0b11], dtype=np.uint64))
    report = MeshRepairReport(
        initial=MeshInspection(
            vertex_count=8,
            face_count=12,
            component_count=2,
            boundary_edge_count=4,
            nonmanifold_edge_count=0,
            degenerate_face_count=0,
            duplicate_face_count=0,
            broken_face_count=0,
            watertight=False,
            winding_consistent=True,
        ),
        after_cleanup=MeshInspection(
            vertex_count=8,
            face_count=12,
            component_count=2,
            boundary_edge_count=4,
            nonmanifold_edge_count=0,
            degenerate_face_count=0,
            duplicate_face_count=0,
            broken_face_count=0,
            watertight=False,
            winding_consistent=True,
        ),
        final=MeshInspection(
            vertex_count=8,
            face_count=12,
            component_count=1,
            boundary_edge_count=0,
            nonmanifold_edge_count=0,
            degenerate_face_count=0,
            duplicate_face_count=0,
            broken_face_count=0,
            watertight=True,
            winding_consistent=True,
        ),
        attempted_repair=True,
        repair_backend="pymeshfix",
        repair_succeeded=True,
        actions=(
            MeshRepairAction(
                name="meshfix_repair", applied=True, detail="Closed the mesh."
            ),
        ),
    )
    result = VoxelizationResult(
        metadata=metadata, dense=dense, sparse=None, repair_report=report
    )

    out_dir = Path(".vvox-runtime/test-io")
    write_result(result, out_dir)

    metadata_json = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_json["shape_xyz"] == [2, 2, 2]
    assert metadata_json["mesh_repair"]["issues_found"] == [
        "non_watertight",
        "multiple_components",
        "open_boundaries",
    ]
    assert metadata_json["mesh_repair"]["fixed_issues"] == [
        "non_watertight",
        "multiple_components",
        "open_boundaries",
    ]
    assert (out_dir / "dense.npz").exists()


def test_write_result_includes_voxelization_diagnostics_when_fallback_is_used():
    metadata = GridMetadata(
        shape_xyz=(2, 2, 2), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=1
    )
    dense = DenseGrid(metadata=metadata, packed_bits=np.array([0b11], dtype=np.uint64))
    diagnostics = VoxelizationDiagnostics(
        odd_columns_detected=3,
        odd_columns_resolved=3,
        odd_columns_remaining=0,
        fallback_offsets_tested=((0.001, 0.0), (-0.001, 0.0)),
        applied_fallbacks=((0.001, 0.0, 2), (-0.001, 0.0, 1)),
    )
    result = VoxelizationResult(metadata=metadata, dense=dense, diagnostics=diagnostics)

    out_dir = Path(".vvox-runtime/test-io-diagnostics")
    write_result(result, out_dir)

    metadata_json = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_json["voxelization_diagnostics"]["odd_columns_detected"] == 3
    assert (
        metadata_json["voxelization_diagnostics"]["applied_fallbacks"][0][
            "resolved_columns"
        ]
        == 2
    )


def test_write_result_includes_v2_backend_and_robust_diagnostics():
    metadata = GridMetadata(
        shape_xyz=(2, 2, 2), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=0
    )
    diagnostics = VoxelizationDiagnostics(
        backend="cpu",
        semantics_version=2,
        float32_columns=3,
        float32_uncertain=1,
        float64_resolved=1,
        uncertainty_reasons=(("edge_function", 1),),
    )
    result = VoxelizationResult(metadata=metadata, diagnostics=diagnostics)
    out_dir = Path(".vvox-runtime/test-io-v2-diagnostics")

    write_result(result, out_dir)

    payload = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    saved = payload["voxelization_diagnostics"]
    assert saved["backend"] == "cpu"
    assert saved["semantics_version"] == 2
    assert saved["float64_resolved"] == 1
    assert saved["uncertainty_reasons"] == {"edge_function": 1}
