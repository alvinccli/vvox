from __future__ import annotations

import numpy as np
import pytest
import trimesh

pytest.importorskip("numba")

from vvox import voxelize_mesh, voxelize_mesh_on_grid
from vvox.backends.cpu import CpuBackend
from vvox.errors import MemoryLimitError
from vvox.robust import exact_grid
from vvox.types import GridMetadata


def _boundary_aligned_box():
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    mesh.apply_translation((1.5, 1.5, 1.5))
    return mesh


def test_cpu_dense_sparse_and_oracle_are_identical():
    mesh = _boundary_aligned_box()

    result = voxelize_mesh_on_grid(
        mesh,
        shape_xyz=(4, 4, 4),
        origin_xyz=(0.0, 0.0, 0.0),
        pitch=1.0,
        backend="cpu",
        outputs=("dense", "sparse"),
    )

    expected = exact_grid(np.asarray(mesh.triangles, dtype=np.float32), (4, 4, 4))
    np.testing.assert_array_equal(result.dense.to_numpy(order="zyx"), expected)
    np.testing.assert_array_equal(result.sparse.to_dense(order="zyx"), expected)
    assert result.diagnostics.backend == "cpu"
    assert result.diagnostics.semantics_version == 2
    assert result.diagnostics.unresolved_columns == 0


def test_cpu_sparse_only_does_not_return_or_materialize_dense_output():
    result = voxelize_mesh(
        trimesh.creation.icosphere(subdivisions=1),
        pitch=0.25,
        backend="cpu",
        outputs=("sparse",),
    )

    assert result.dense is None
    assert result.sparse is not None
    assert result.to_numpy().sum() > 0


def test_cpu_memory_limit_reports_host_memory():
    with pytest.raises(MemoryLimitError, match="Estimated host memory"):
        voxelize_mesh(
            trimesh.creation.box(),
            pitch=0.1,
            backend="cpu",
            outputs=("dense",),
            memory_limit_gb=1.0e-12,
        )


def test_cpu_direct_backend_is_invariant_to_triangle_permutation():
    mesh = trimesh.creation.box(extents=(2.5, 2.5, 2.5))
    mesh.apply_translation((2.0, 2.0, 2.0))
    triangles = np.asarray(mesh.triangles, dtype=np.float32)
    metadata = GridMetadata((5, 5, 5), (0.0, 0.0, 0.0), 1.0, 0)
    backend = CpuBackend()

    reference = backend.voxelize(triangles, metadata, ("dense",))
    permutation = np.random.default_rng(7).permutation(len(triangles))
    permuted = backend.voxelize(triangles[permutation], metadata, ("dense",))

    np.testing.assert_array_equal(
        reference.dense.packed_bits, permuted.dense.packed_bits
    )


def test_seeded_cpu_fast_path_matches_exact_oracle():
    rng = np.random.default_rng(1234)
    backend = CpuBackend()
    metadata = GridMetadata((6, 6, 6), (0.0, 0.0, 0.0), 1.0, 0)
    for _ in range(5):
        extent = rng.uniform(1.0, 3.0, size=3)
        center = rng.uniform(1.5, 4.5, size=3)
        mesh = trimesh.creation.box(extents=extent)
        mesh.apply_translation(center)
        triangles = np.asarray(mesh.triangles, dtype=np.float32)

        result = backend.voxelize(triangles, metadata, ("dense",))
        expected = exact_grid(triangles, metadata.shape_xyz)

        np.testing.assert_array_equal(result.dense.to_numpy(order="zyx"), expected)


def test_float64_world_to_voxel_conversion_preserves_large_offset_geometry():
    local = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    shifted = local.copy()
    shifted.apply_translation((1.0e9, -1.0e9, 1.0e9))

    local_result = voxelize_mesh_on_grid(
        local,
        shape_xyz=(4, 4, 4),
        origin_xyz=(-2.0, -2.0, -2.0),
        pitch=1.0,
        backend="cpu",
        outputs=("dense",),
    )
    shifted_result = voxelize_mesh_on_grid(
        shifted,
        shape_xyz=(4, 4, 4),
        origin_xyz=(1.0e9 - 2.0, -1.0e9 - 2.0, 1.0e9 - 2.0),
        pitch=1.0,
        backend="cpu",
        outputs=("dense",),
    )

    np.testing.assert_array_equal(
        local_result.dense.packed_bits, shifted_result.dense.packed_bits
    )
