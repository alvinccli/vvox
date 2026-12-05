from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from vvox import pipeline, prepare_mesh, validate_prepared_mesh, voxelize_mesh_on_grid
from vvox.backends.base import BackendResult
from vvox.backends.selection import cuda_available
from vvox.mesh import MeshData, normalize_grid
from vvox.types import VoxelizationDiagnostics


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_edge_touching_boxes_fill_both_solids_on_a_fixed_grid(backend):
    if backend == "cuda" and not cuda_available()[0]:
        pytest.skip("CUDA device not available")
    if backend == "cpu":
        pytest.importorskip("numba")
    first = trimesh.creation.box()
    second = first.copy().apply_translation((1.0, 1.0, 0.0))
    mesh = prepare_mesh(trimesh.util.concatenate((first, second)), repair=False)
    validated = validate_prepared_mesh(mesh.to_mesh_arrays())
    result = voxelize_mesh_on_grid(
        validated,
        shape_xyz=(5, 5, 3),
        origin_xyz=(-0.75,) * 3,
        pitch=0.5,
        outputs=("dense", "sparse"),
        backend=backend,
        device=0,
        repair=False,
    )
    expected = np.zeros((5, 5, 3), dtype=np.uint8)
    expected[:3, :3, :3] = 1
    expected[2:, 2:, :3] = 1
    np.testing.assert_array_equal(result.dense.to_numpy(), expected)
    np.testing.assert_array_equal(result.sparse.to_dense(), expected)


def test_normalize_grid_accepts_rectangular_fixed_grid():
    shape, origin, pitch = normalize_grid([8, 10, 12], [-1.0, -2.0, -3.0], 0.25)

    assert shape == (8, 10, 12)
    assert origin == (-1.0, -2.0, -3.0)
    assert pitch == 0.25


@pytest.mark.parametrize(
    ("shape_xyz", "origin_xyz", "pitch"),
    [
        ((0, 10, 10), (0.0, 0.0, 0.0), 1.0),
        ((10, 10), (0.0, 0.0, 0.0), 1.0),
        ((10.5, 10, 10), (0.0, 0.0, 0.0), 1.0),
        ((10, 10, 10), (0.0, 0.0), 1.0),
        ((10, 10, 10), (0.0, 0.0, 0.0), 0.0),
        ((10, 10, 10), (0.0, float("nan"), 0.0), 1.0),
    ],
)
def test_normalize_grid_rejects_invalid_fixed_grid(shape_xyz, origin_xyz, pitch):
    with pytest.raises(ValueError):
        normalize_grid(shape_xyz, origin_xyz, pitch)


def test_voxelize_mesh_on_grid_uses_caller_grid(monkeypatch):
    triangles_world = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    mesh = MeshData(
        path=Path("mesh.stl"),
        triangles_world=triangles_world,
        bounds_min=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        bounds_max=np.array([0.5, 0.5, 0.0], dtype=np.float32),
        repair_report=None,
    )
    observed = {}

    monkeypatch.setattr(pipeline, "load_mesh", lambda path, repair=True: mesh)

    class FakeBackend:
        name = "cpu"

        def estimate_memory_bytes(self, shape_xyz, triangle_count, outputs):
            return 0

        def voxelize(self, triangles_voxel, metadata, outputs):
            observed["triangles_voxel"] = np.array(triangles_voxel, copy=True)
            observed["metadata"] = metadata
            observed["outputs"] = outputs
            return BackendResult(None, None, VoxelizationDiagnostics())

    def fake_select_backend(backend, *, device):
        observed["backend"] = backend
        observed["device"] = device
        return FakeBackend()

    monkeypatch.setattr(pipeline, "select_backend", fake_select_backend)

    result = pipeline.voxelize_mesh_on_grid(
        Path("input.stl"),
        shape_xyz=(8, 10, 12),
        origin_xyz=(-1.0, -2.0, -3.0),
        pitch=0.5,
        outputs=("dense",),
        backend="cpu",
        device=2,
    )

    assert result.metadata.shape_xyz == (8, 10, 12)
    assert result.metadata.origin_xyz == (-1.0, -2.0, -3.0)
    assert result.metadata.pitch == 0.5
    assert result.metadata.padding_voxels == 0
    assert observed["outputs"] == ("dense",)
    assert observed["backend"] == "cpu"
    assert observed["device"] == 2
    np.testing.assert_allclose(
        observed["triangles_voxel"],
        (
            triangles_world.astype(np.float64)
            - np.array([-1.0, -2.0, -3.0], dtype=np.float64)
        ).astype(np.float32)
        / np.float32(0.5),
    )
