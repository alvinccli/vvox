from __future__ import annotations

import numpy as np
import pytest
import trimesh

from vvox.backend import get_cupy, get_raw_module, use_device
from vvox.backends.cuda import (
    CudaBackend,
    _make_dense,
    _make_sparse,
    _pack_overrides,
)
from vvox.backends.selection import cuda_available
from vvox.robust import exact_grid
from vvox.types import GridMetadata


def test_pack_overrides_uses_sorted_columns_and_inclusive_intervals():
    columns, offsets, starts, ends = _pack_overrides(
        {9: [(1, 1), (3, 5)], 2: [], 7: [(0, 4)]}
    )

    np.testing.assert_array_equal(columns, np.asarray([2, 7, 9], dtype=np.int32))
    np.testing.assert_array_equal(offsets, np.asarray([0, 0, 1, 3], dtype=np.int64))
    np.testing.assert_array_equal(starts, np.asarray([0, 1, 3], dtype=np.int32))
    np.testing.assert_array_equal(ends, np.asarray([4, 1, 5], dtype=np.int32))


@pytest.mark.skipif(not cuda_available()[0], reason="CUDA device not available")
def test_cuda_override_kernels_pack_dense_and_sparse_identically():
    cp = get_cupy()
    metadata = GridMetadata((10, 9, 11), (0.0, 0.0, 0.0), 1.0, 0)
    overrides = {
        0: [(0, 0)],
        17: [(2, 4), (8, 8)],
        45: [],
        89: [(7, 10)],
    }
    expected = np.zeros((11, 9, 10), dtype=np.uint8)
    nx, _ny, _nz = metadata.shape_xyz
    for column, intervals in overrides.items():
        x = column % nx
        y = column // nx
        for start, end in intervals:
            expected[start : end + 1, y, x] = 1

    with use_device(cp, 0):
        module = get_raw_module(cp)
        override_buffers = tuple(
            cp.asarray(values) for values in _pack_overrides(overrides)
        )
        empty_depths = cp.empty(0, dtype=cp.float32)
        empty_contributions = cp.empty(0, dtype=cp.int8)
        empty_offsets = cp.zeros(1, dtype=cp.int64)
        empty_uncertainty = cp.empty(0, dtype=cp.uint32)

        dense = _make_dense(
            cp,
            module.get_function("fill_dense_v2"),
            module.get_function("fill_dense_overrides_v2"),
            empty_depths,
            empty_contributions,
            empty_offsets,
            empty_uncertainty,
            metadata,
            0,
            override_buffers,
        )
        sparse = _make_sparse(
            cp,
            module.get_function("mark_active_bricks_v2"),
            module.get_function("fill_sparse_bricks_v2"),
            module.get_function("mark_override_bricks_v2"),
            module.get_function("fill_sparse_overrides_v2"),
            empty_depths,
            empty_contributions,
            empty_offsets,
            empty_uncertainty,
            metadata,
            0,
            override_buffers,
        )

    np.testing.assert_array_equal(dense.to_numpy(order="zyx"), expected)
    np.testing.assert_array_equal(sparse.to_dense(order="zyx"), expected)


@pytest.mark.skipif(not cuda_available()[0], reason="CUDA device not available")
def test_cuda_remains_correct_without_numba_resolver(monkeypatch):
    monkeypatch.setattr("vvox.robust._compiled_float64_batch", lambda: None)
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    mesh.apply_translation((1.5, 1.5, 1.5))
    triangles = np.asarray(mesh.triangles, dtype=np.float32)
    metadata = GridMetadata((4, 4, 4), (0.0, 0.0, 0.0), 1.0, 0)

    result = CudaBackend().voxelize(triangles, metadata, ("dense", "sparse"))
    expected = exact_grid(triangles, metadata.shape_xyz)

    assert result.diagnostics.float32_uncertain > 0
    np.testing.assert_array_equal(result.dense.to_numpy(order="zyx"), expected)
    np.testing.assert_array_equal(result.sparse.to_dense(order="zyx"), expected)
