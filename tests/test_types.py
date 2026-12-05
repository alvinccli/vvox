import numpy as np
import pytest

from vvox.types import (
    DenseGrid,
    GridMetadata,
    MeshArrays,
    MeshInspection,
    MeshRepairReport,
    SparseBrickGrid,
    VoxelizationResult,
)


def test_mesh_arrays_copies_and_normalizes_inputs():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int16)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    mesh = MeshArrays(vertices=vertices, faces=faces)
    vertices[0, 0] = 9
    faces[0, 0] = 2

    assert mesh.vertices.dtype == np.float64
    assert mesh.faces.dtype == np.int64
    assert mesh.vertices[0, 0] == 0.0
    assert mesh.faces[0, 0] == 0


@pytest.mark.parametrize(
    ("vertices", "faces", "message"),
    [
        (np.empty((0, 3)), np.array([[0, 0, 0]]), "vertices"),
        (np.zeros((3, 2)), np.array([[0, 1, 2]]), "vertices"),
        (
            np.array([[0.0, 0.0, np.nan], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[0, 1, 2]]),
            "finite",
        ),
        (np.zeros((3, 3)), np.empty((0, 3), dtype=np.int64), "faces"),
        (np.zeros((3, 3)), np.array([[0.0, 1.0, 2.0]]), "integer"),
        (np.zeros((3, 3)), np.array([[0, 1, 3]]), "outside"),
        (np.zeros((3, 3)), np.array([[-1, 1, 2]]), "outside"),
    ],
)
def test_mesh_arrays_rejects_invalid_inputs(vertices, faces, message):
    with pytest.raises(ValueError, match=message):
        MeshArrays(vertices=vertices, faces=faces)


def test_dense_grid_unpacking_round_trip():
    metadata = GridMetadata(
        shape_xyz=(4, 2, 2), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=1
    )
    flat = np.zeros(metadata.voxel_count, dtype=np.uint8)
    flat[[0, 3, 7, 10]] = 1
    packed = np.zeros((metadata.voxel_count + 63) // 64, dtype=np.uint64)
    for index in np.flatnonzero(flat):
        packed[index >> 6] |= np.uint64(1) << np.uint64(index & 63)

    dense = DenseGrid(metadata=metadata, packed_bits=packed)
    unpacked = dense.to_numpy(order="zyx")
    unpacked_default = dense.to_numpy()

    assert unpacked.shape == (2, 2, 4)
    assert unpacked_default.shape == (4, 2, 2)
    np.testing.assert_array_equal(unpacked_default, np.transpose(unpacked, (2, 1, 0)))
    assert int(unpacked.sum()) == 4
    assert unpacked.reshape(-1)[[0, 3, 7, 10]].tolist() == [1, 1, 1, 1]


def test_sparse_brick_to_dense():
    metadata = GridMetadata(
        shape_xyz=(8, 7, 6), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=0
    )
    brick_words = np.zeros((1, 8), dtype=np.uint64)
    bit_indices = [0, 9, 73]
    for bit in bit_indices:
        brick_words[0, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)

    sparse = SparseBrickGrid(
        metadata=metadata,
        brick_size=8,
        brick_coords=np.array([[0, 0, 0]], dtype=np.int32),
        brick_words=brick_words,
    )
    dense = sparse.to_dense()

    assert dense.shape == metadata.shape_xyz
    assert int(dense.sum()) == len(bit_indices)
    assert dense[0, 0, 0] == 1
    assert dense[1, 1, 0] == 1
    assert dense[1, 1, 1] == 1


def test_unpacking_handles_strides_partial_words_and_clipped_bricks():
    metadata = GridMetadata((9, 11, 17), (0.0, 0.0, 0.0), 1.0, 0)
    rng = np.random.default_rng(22)
    data = rng.integers(0, 2, size=(17, 11, 9), dtype=np.uint8)
    flat = np.pad(data.ravel(), (0, (-data.size) % 64), constant_values=1)
    words = np.packbits(flat, bitorder="little").view("<u8")
    strided = np.empty((len(words), 2), dtype=">u8")
    strided[:, 0] = words
    dense = DenseGrid(metadata, strided[:, 0])
    np.testing.assert_array_equal(dense.to_numpy(order="zyx"), data)
    np.testing.assert_array_equal(
        DenseGrid(metadata, np.repeat(words, 2)[::2]).to_numpy(), data.T
    )

    padded = np.pad(data, ((0, 7), (0, 5), (0, 7)), constant_values=1)
    bricks = padded.reshape(3, 8, 2, 8, 2, 8).transpose(0, 2, 4, 1, 3, 5)
    coords = np.argwhere(np.ones((3, 2, 2)))[:, ::-1]
    brick_words = np.packbits(bricks.reshape(-1, 512), axis=1, bitorder="little").view(
        "<u8"
    )
    sparse = SparseBrickGrid(metadata, 8, coords[::-1], brick_words[::-1])
    np.testing.assert_array_equal(sparse.to_dense(order="zyx"), data)
    np.testing.assert_array_equal(sparse.to_dense(), data.T)


def test_voxelization_result_to_numpy_uses_available_representation():
    metadata = GridMetadata(
        shape_xyz=(8, 7, 6), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=0
    )
    packed = np.zeros(8, dtype=np.uint64)
    packed[0] = np.uint64(1)
    dense = DenseGrid(metadata=metadata, packed_bits=packed)

    dense_result = VoxelizationResult(metadata=metadata, dense=dense)
    assert dense_result.to_numpy().shape == metadata.shape_xyz
    assert dense_result.to_numpy().reshape(-1)[0] == 1

    brick_words = np.zeros((1, 8), dtype=np.uint64)
    brick_words[0, 0] = np.uint64(1)
    sparse = SparseBrickGrid(
        metadata=metadata,
        brick_size=8,
        brick_coords=np.array([[0, 0, 0]], dtype=np.int32),
        brick_words=brick_words,
    )
    sparse_result = VoxelizationResult(metadata=metadata, sparse=sparse)
    np.testing.assert_array_equal(sparse_result.to_numpy(), sparse.to_dense())


def test_voxelization_result_to_numpy_requires_an_output():
    metadata = GridMetadata(
        shape_xyz=(1, 1, 1), origin_xyz=(0.0, 0.0, 0.0), pitch=1.0, padding_voxels=0
    )

    with pytest.raises(ValueError, match="neither dense nor sparse"):
        VoxelizationResult(metadata=metadata).to_numpy()


def test_mesh_repair_report_fix_counts():
    initial = MeshInspection(
        vertex_count=10,
        face_count=20,
        component_count=2,
        boundary_edge_count=6,
        nonmanifold_edge_count=2,
        degenerate_face_count=1,
        duplicate_face_count=1,
        broken_face_count=0,
        watertight=False,
        winding_consistent=True,
    )
    final = MeshInspection(
        vertex_count=9,
        face_count=22,
        component_count=1,
        boundary_edge_count=0,
        nonmanifold_edge_count=0,
        degenerate_face_count=0,
        duplicate_face_count=0,
        broken_face_count=0,
        watertight=True,
        winding_consistent=True,
    )
    report = MeshRepairReport(
        initial=initial,
        after_cleanup=initial,
        final=final,
        attempted_repair=True,
        repair_backend="pymeshfix",
        repair_succeeded=True,
    )

    assert report.fixed_issues == (
        "non_watertight",
        "multiple_components",
        "open_boundaries",
        "nonmanifold_edges",
        "degenerate_faces",
        "duplicate_faces",
    )
    assert report.remaining_issues == ()
    assert report.fix_counts["components_closed"] == 1
    assert report.fix_counts["boundary_edges_closed"] == 6
    assert report.fix_counts["face_count_delta"] == 2
