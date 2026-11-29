import numpy as np
import pytest
import trimesh

from vvox.backends.cpu import cpu_available
from vvox.backends.selection import cuda_available
from vvox.pipeline import voxelize_mesh

requires_cpu = pytest.mark.skipif(not cpu_available()[0], reason="Numba not available")
requires_cuda = pytest.mark.skipif(
    not cuda_available()[0], reason="CUDA device not available"
)


@requires_cuda
def test_voxelize_mesh_dense_sparse_equivalence():
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    result = voxelize_mesh(mesh, pitch=0.25, outputs=("dense", "sparse"))

    assert result.dense is not None
    assert result.sparse is not None
    assert result.repair_report is not None
    assert result.repair_report.repair_succeeded
    assert result.to_numpy().shape == result.sparse.to_dense().shape
    assert (result.to_numpy() == result.sparse.to_dense()).all()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=requires_cpu),
        pytest.param("cuda", marks=requires_cuda),
    ],
)
def test_voxelize_3mf_uses_robust_v2_resolution(tmp_path, backend):
    # The top face sits just below a layer of voxel centers, within the float32
    # crossing-depth error bound. Float64 can resolve which side they are on.
    height = 1.5 - 2**-20
    mesh_path = tmp_path / "near-center-box.3mf"
    trimesh.creation.box(extents=(2.0, 2.0, height)).export(mesh_path)

    result = voxelize_mesh(
        mesh_path, pitch=1.0, outputs=("dense", "sparse"), backend=backend, repair=False
    )

    assert result.dense is not None
    assert result.sparse is not None
    assert result.diagnostics is not None
    assert result.diagnostics.backend == backend
    assert result.diagnostics.semantics_version == 2
    assert result.diagnostics.float32_uncertain >= 1
    assert result.diagnostics.float64_resolved >= 1
    assert result.diagnostics.unresolved_columns == 0
    assert not result.diagnostics.parity_fallback_applied

    expected = np.zeros((4, 4, 4), dtype=bool)
    expected[1:3, 1:3, 1] = True
    np.testing.assert_array_equal(result.dense.to_numpy(), expected)
    np.testing.assert_array_equal(result.sparse.to_dense(), expected)
