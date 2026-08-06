from pathlib import Path

import pytest

from vvox.backend import configure_cuda_environment

configure_cuda_environment()
cp = pytest.importorskip("cupy")
trimesh = pytest.importorskip("trimesh")

from vvox.pipeline import voxelize_mesh


def _has_cuda_device() -> bool:
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_cuda_device(), reason="CUDA device not available")
def test_voxelize_mesh_dense_sparse_equivalence():
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    result = voxelize_mesh(mesh, pitch=0.25, outputs=("dense", "sparse"))

    assert result.dense is not None
    assert result.sparse is not None
    assert result.repair_report is not None
    assert result.repair_report.repair_succeeded
    assert result.to_numpy().shape == result.sparse.to_dense().shape
    assert (result.to_numpy() == result.sparse.to_dense()).all()


@pytest.mark.skipif(not _has_cuda_device(), reason="CUDA device not available")
def test_voxelize_3mf_uses_robust_v2_resolution():
    mesh_path = Path("stl/cyl_shell_bcc_cyl_lattice_v1_mesh_tol_0p1.3mf")
    if not mesh_path.exists():
        pytest.skip("3MF regression mesh not present in workspace")

    result = voxelize_mesh(
        mesh_path, pitch=0.05, outputs=("dense", "sparse"), repair=False
    )

    assert result.dense is not None
    assert result.sparse is not None
    assert result.diagnostics is not None
    assert result.diagnostics.semantics_version == 2
    assert result.diagnostics.float32_uncertain >= 1
    assert result.diagnostics.float64_resolved >= 1
    assert result.diagnostics.unresolved_columns == 0
    assert not result.diagnostics.parity_fallback_applied
    assert result.dense.to_numpy().shape == result.sparse.to_dense().shape
    assert (result.dense.to_numpy() == result.sparse.to_dense()).all()
