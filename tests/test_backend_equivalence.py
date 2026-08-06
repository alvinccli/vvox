from __future__ import annotations

import numpy as np
import pytest
import trimesh

pytest.importorskip("numba")

from vvox.backends.cpu import CpuBackend
from vvox.backends.cuda import CudaBackend
from vvox.backends.selection import cuda_available
from vvox.types import GridMetadata

pytestmark = pytest.mark.skipif(
    not cuda_available()[0], reason="CUDA device not available"
)


@pytest.mark.parametrize("boundary_aligned", [False, True])
def test_cpu_cuda_packed_outputs_are_byte_identical(boundary_aligned):
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    translation = (1.5, 1.5, 1.5) if boundary_aligned else (1.25, 1.25, 1.25)
    mesh.apply_translation(translation)
    triangles = np.asarray(mesh.triangles, dtype=np.float32)
    metadata = GridMetadata((4, 4, 4), (0.0, 0.0, 0.0), 1.0, 0)

    cpu = CpuBackend().voxelize(triangles, metadata, ("dense", "sparse"))
    cuda = CudaBackend().voxelize(triangles, metadata, ("dense", "sparse"))

    np.testing.assert_array_equal(cpu.dense.packed_bits, cuda.dense.packed_bits)
    np.testing.assert_array_equal(cpu.sparse.brick_coords, cuda.sparse.brick_coords)
    np.testing.assert_array_equal(cpu.sparse.brick_words, cuda.sparse.brick_words)
    if boundary_aligned:
        assert cuda.diagnostics.float32_uncertain > 0


def test_cpu_cuda_match_for_overlapping_components_and_cavity():
    outer = trimesh.creation.box(extents=(4.0, 4.0, 4.0))
    outer.apply_translation((2.5, 2.5, 2.5))
    inner = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    inner.apply_translation((2.5, 2.5, 2.5))
    outer_triangles = np.asarray(outer.triangles, dtype=np.float32)
    inner_triangles = np.asarray(inner.triangles, dtype=np.float32)[:, ::-1]
    triangles = np.concatenate((outer_triangles, inner_triangles))
    metadata = GridMetadata((6, 6, 6), (0.0, 0.0, 0.0), 1.0, 0)

    cpu = CpuBackend().voxelize(triangles, metadata, ("dense",))
    cuda = CudaBackend().voxelize(triangles, metadata, ("dense",))

    np.testing.assert_array_equal(cpu.dense.packed_bits, cuda.dense.packed_bits)
