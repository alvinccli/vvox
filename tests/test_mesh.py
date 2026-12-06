import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

import vvox.mesh as mesh_module
from vvox.errors import InvalidMeshError
from vvox.mesh import derive_grid, load_mesh, prepare_mesh, validate_prepared_mesh
from vvox.types import MeshArrays, PreparedMesh


def _write_minimal_3mf(path: Path) -> None:
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    ]
    verts_xml = "".join(f'<vertex x="{x}" y="{y}" z="{z}" />' for x, y, z in vertices)
    tris_xml = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}" />' for a, b, c in faces)
    model_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model" name="box">
      <mesh>
        <vertices>{verts_xml}</vertices>
        <triangles>{tris_xml}</triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1" />
  </build>
</model>"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("3D/3dmodel.model", model_xml)


def test_derive_grid_adds_padding():
    bounds_min = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    bounds_max = np.array([3.0, 4.0, 5.0], dtype=np.float32)

    shape_xyz, origin_xyz = derive_grid(
        bounds_min, bounds_max, pitch=0.5, padding_voxels=1
    )

    assert shape_xyz == (6, 6, 6)
    assert origin_xyz == (0.5, 1.5, 2.5)


def test_load_mesh_normalizes_stl_box_without_topology_repair():
    work = Path(".vvox-runtime/test-mesh-clean")
    work.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    mesh_path = work / "box.stl"
    mesh.export(mesh_path)

    loaded = load_mesh(mesh_path)
    report = loaded.repair_report

    assert report.issues_found == ()
    assert report.repair_succeeded
    assert report.final.watertight
    assert not report.attempted_repair
    assert any(
        action.name == "merge_vertices" and action.applied for action in report.actions
    )


def test_load_mesh_supports_3mf():
    work = Path(".vvox-runtime/test-mesh-3mf")
    work.mkdir(parents=True, exist_ok=True)
    mesh_path = work / "box.3mf"
    _write_minimal_3mf(mesh_path)

    loaded = load_mesh(mesh_path, repair=False)

    assert loaded.triangle_count == 12
    assert loaded.repair_report.repair_succeeded
    assert loaded.repair_report.issues_found == ()
    assert loaded.bounds_min.tolist() == [0.0, 0.0, 0.0]
    assert loaded.bounds_max.tolist() == [1.0, 1.0, 1.0]


def test_load_mesh_accepts_trimesh_without_mutating_caller():
    box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    vertices = np.vstack((np.asarray(box.vertices), [[9.0, 9.0, 9.0]]))
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.asarray(box.faces), process=False
    )
    original_vertices = np.asarray(mesh.vertices).copy()
    original_faces = np.asarray(mesh.faces).copy()

    loaded = load_mesh(mesh, repair=False)

    assert loaded.path is None
    assert loaded.triangle_count == 12
    assert loaded.bounds_min.tolist() == [-0.5, -1.0, -1.5]
    assert loaded.bounds_max.tolist() == [0.5, 1.0, 1.5]
    np.testing.assert_array_equal(mesh.vertices, original_vertices)
    np.testing.assert_array_equal(mesh.faces, original_faces)


def test_load_mesh_accepts_mesh_arrays():
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    mesh = MeshArrays(vertices=box.vertices, faces=box.faces)

    loaded = load_mesh(mesh, repair=False)

    assert loaded.path is None
    assert loaded.triangle_count == 12
    assert loaded.repair_report.repair_succeeded


def test_prepare_mesh_exposes_the_final_immutable_indexed_surface():
    box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    vertices = np.vstack((np.asarray(box.vertices), [[9.0, 9.0, 9.0]]))
    source = MeshArrays(vertices=vertices, faces=box.faces)

    prepared = prepare_mesh(source, repair=False)

    assert isinstance(prepared, PreparedMesh)
    assert prepared.source_path is None
    assert prepared.vertices.shape == (8, 3)
    assert prepared.faces.shape == (12, 3)
    assert prepared.triangle_count == 12
    assert prepared.bounds_min.tolist() == [-0.5, -1.0, -1.5]
    assert prepared.bounds_max.tolist() == [0.5, 1.0, 1.5]
    assert not prepared.vertices.flags.writeable
    assert not prepared.faces.flags.writeable
    assert prepared.to_dict()["repair"]["repair_succeeded"]


def test_load_mesh_reuses_prepared_mesh_without_second_cleanup(monkeypatch):
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    prepared = prepare_mesh(
        MeshArrays(vertices=box.vertices, faces=box.faces),
        repair=False,
    )

    def fail_coercion(*args, **kwargs):
        raise AssertionError("prepared mesh must bypass loading and cleanup")

    monkeypatch.setattr(mesh_module, "_coerce_mesh_input", fail_coercion)
    loaded = load_mesh(prepared)

    assert loaded.prepared_mesh is prepared
    assert loaded.triangle_count == prepared.triangle_count
    np.testing.assert_allclose(loaded.bounds_min, prepared.bounds_min)
    np.testing.assert_allclose(loaded.bounds_max, prepared.bounds_max)


def test_validate_prepared_mesh_preserves_arrays_exactly() -> None:
    box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    source = MeshArrays(vertices=box.vertices, faces=box.faces)

    prepared = validate_prepared_mesh(source)

    np.testing.assert_array_equal(prepared.vertices, source.vertices)
    np.testing.assert_array_equal(prepared.faces, source.faces)
    assert prepared.repair_report.repair_succeeded
    assert prepared.repair_report.actions[0].name == "validate_prepared_mesh"
    assert not prepared.repair_report.actions[0].applied


def test_validate_prepared_mesh_rejects_cleanup_needing_input() -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    faces = np.vstack((box.faces, box.faces[0]))

    with pytest.raises(InvalidMeshError, match="without modifying") as exc_info:
        validate_prepared_mesh(MeshArrays(vertices=box.vertices, faces=faces))

    assert "duplicate_faces" in exc_info.value.repair_report.remaining_issues


def test_cleanup_cancels_opposite_fins_and_keeps_the_net_face_orientation():
    box = trimesh.creation.box()
    a, b, c = box.faces[0]
    tip = len(box.vertices)
    vertices = np.vstack((box.vertices, [[2.0, 2.0, 2.0]]))
    faces = np.vstack((box.faces, [b, c, a], [b, a, c], [a, b, tip], [b, a, tip]))
    prepared = prepare_mesh(MeshArrays(vertices, faces), repair=False)
    np.testing.assert_array_equal(prepared.vertices, box.vertices)
    np.testing.assert_array_equal(prepared.faces, box.faces)
    assert prepared.repair_report.final.watertight
    validate_prepared_mesh(prepared.to_mesh_arrays())


def test_closed_boxes_can_share_an_edge_without_meshfix():
    first = trimesh.creation.box()
    second = first.copy().apply_translation((1.0, 1.0, 0.0))
    prepared = prepare_mesh(trimesh.util.concatenate((first, second)))
    report = prepared.repair_report
    assert report.final.closed_for_winding and not report.final.watertight
    assert report.final.nonmanifold_edge_count == 1
    assert report.final.signed_volume == pytest.approx(2.0)
    assert not report.attempted_repair
    validated = validate_prepared_mesh(prepared.to_mesh_arrays())
    np.testing.assert_array_equal(validated.faces, prepared.faces)


def test_an_isolated_opposite_face_pair_leaves_no_repairable_surface():
    mesh = MeshArrays(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [(0, 1, 2), (2, 1, 0)]
    )
    with pytest.raises(InvalidMeshError) as error:
        prepare_mesh(mesh)
    report = error.value.repair_report
    assert report.final.face_count == 0
    assert not report.attempted_repair and not report.repair_succeeded


def test_even_edge_incidence_requires_equal_forward_and_reverse_uses():
    # Four disks meet at each rim edge. Three run in one direction.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] + [
        (0.25, 0.25, z) for z in (1, 2, 3, -1)
    ]
    faces = [
        [a, b, tip] if tip < 6 else [b, a, tip]
        for tip in range(3, 7)
        for a, b in ((0, 1), (1, 2), (2, 0))
    ]
    with pytest.raises(InvalidMeshError) as error:
        validate_prepared_mesh(MeshArrays(vertices, faces))
    final = error.value.repair_report.final
    assert final.boundary_edge_count == 0 and final.nonmanifold_edge_count == 3
    assert not final.winding_consistent


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
def test_corner_welding_and_small_faces_are_unit_invariant(scale):
    vertices = trimesh.creation.box().triangles.reshape(-1, 3).copy()
    vertices += np.random.default_rng(13).uniform(-1e-9, 1e-9, vertices.shape)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    prepared = prepare_mesh(MeshArrays(vertices * scale, faces), repair=False)
    assert len(prepared.vertices) == 8 and len(prepared.faces) == 12
    assert prepared.repair_report.final.signed_volume / scale**3 == pytest.approx(1.0)
    validate_prepared_mesh(prepared.to_mesh_arrays())


def test_hole_filling_rejects_double_sided_caps_on_disjoint_triangles():
    torus = trimesh.creation.torus(
        major_radius=3.0, minor_radius=1.0, major_sections=8, minor_sections=6
    )
    vertices = torus.triangles.reshape(-1, 3).copy()
    vertices += np.random.default_rng(17).normal(0.0, 1e-4, vertices.shape)
    with pytest.raises(InvalidMeshError) as error:
        prepare_mesh(
            MeshArrays(vertices, np.arange(len(vertices)).reshape(-1, 3)), repair=False
        )
    report = error.value.repair_report
    assert report.final.duplicate_face_count or report.final.boundary_edge_count
    assert not report.repair_succeeded


def _flat_fan(sides: int, apex_height: float = 0.0) -> trimesh.Trimesh:
    angles = np.arange(sides) * 2 * np.pi / sides
    rim = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(sides)])
    vertices = np.vstack([[0.0, 0.0, apex_height], rim])
    faces = [[0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)]
    return trimesh.Trimesh(vertices, faces, process=False)


@pytest.mark.parametrize("sides", [3, 4])
def test_hole_filling_rejects_a_cap_that_encloses_no_volume(sides):
    with pytest.raises(InvalidMeshError, match="without enclosing any volume"):
        prepare_mesh(_flat_fan(sides), repair=False)


def test_hole_filling_keeps_a_cap_that_encloses_volume():
    report = prepare_mesh(_flat_fan(4, apex_height=1.0), repair=False).repair_report
    assert report.repair_succeeded
    assert abs(report.final.signed_volume) == pytest.approx(2 / 3)


def test_meshfix_rejects_a_closed_surface_without_volume(monkeypatch):
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    sheet = trimesh.Trimesh(corners, [(0, 1, 3), (0, 3, 2)], process=False)
    # Both sides of the square, split along different diagonals.
    two_sided = trimesh.Trimesh(
        corners, [(0, 1, 3), (0, 3, 2), (0, 2, 1), (1, 2, 3)], process=False
    )
    monkeypatch.setattr(mesh_module, "_apply_meshfix", lambda *_: two_sided)
    with pytest.raises(
        InvalidMeshError, match="MeshFix closed the surface without enclosing"
    ) as error:
        prepare_mesh(sheet)
    report = error.value.repair_report
    assert report.attempted_repair and report.final.closed_for_winding
    assert not report.repair_succeeded


@pytest.mark.parametrize("factor", [1.0, 0.98])
def test_meshfix_checks_volume_against_a_planar_missing_cap(monkeypatch, factor):
    solid = trimesh.creation.cylinder(radius=1.0, height=2.0, sections=12)
    solid.apply_translation((100.0, -50.0, 120.0))
    opened = solid.copy()
    opened.update_faces(opened.face_normals[:, 2] < 0.99)
    candidate = solid.copy()
    candidate.apply_scale(factor)
    monkeypatch.setattr(mesh_module, "_apply_meshfix", lambda *_: candidate)
    if factor == 1.0:
        report = prepare_mesh(opened).repair_report
        assert report.repair_succeeded
    else:
        with pytest.raises(
            InvalidMeshError, match="MeshFix changed the estimated volume"
        ) as error:
            prepare_mesh(opened)
        report = error.value.repair_report
        assert not report.repair_succeeded
    assert report.attempted_repair
    assert report.to_dict()["volume_change_fraction"] == pytest.approx(factor**3 - 1.0)


def test_oppositely_wound_closed_parts_can_have_zero_total_signed_volume():
    first = trimesh.creation.box()
    second = first.copy().apply_translation((3.0, 0.0, 0.0))
    second.invert()
    prepared = prepare_mesh(trimesh.util.concatenate((first, second)), repair=False)
    assert prepared.repair_report.final.signed_volume == pytest.approx(0.0)
    assert prepared.repair_report.final.component_count == 2


def test_load_mesh_rejects_scene_input():
    scene = trimesh.Scene(trimesh.creation.box())

    with pytest.raises(InvalidMeshError, match="trimesh.Scene input is not supported"):
        load_mesh(scene)


@pytest.mark.parametrize("multi_solid_ascii", [False, True])
def test_load_mesh_preserves_watertight_disconnected_components(
    monkeypatch, multi_solid_ascii
):
    work = Path(".vvox-runtime/test-mesh-components")
    work.mkdir(parents=True, exist_ok=True)
    lower = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    upper = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    lower.apply_translation((0.0, 0.0, -1.0))
    upper.apply_translation((0.0, 0.0, 1.0))
    combined = trimesh.util.concatenate((lower, upper))
    mesh_path = work / "two-boxes.stl"
    if multi_solid_ascii:
        mesh_path.write_text(
            "\n".join(part.export(file_type="stl_ascii") for part in (lower, upper)),
            encoding="ascii",
        )
    else:
        combined.export(mesh_path)

    def fail_meshfix(*args, **kwargs):
        raise AssertionError(
            "watertight disconnected components should not require advanced repair"
        )

    monkeypatch.setattr(mesh_module, "_apply_meshfix", fail_meshfix)

    loaded = load_mesh(mesh_path)
    report = loaded.repair_report

    assert report.issues_found == ("multiple_components",)
    assert report.remaining_issues == ("multiple_components",)
    assert report.repair_succeeded
    assert not report.attempted_repair
    assert report.final.component_count == 2
    assert loaded.triangle_count == 24
    assert loaded.bounds_min.tolist() == [-0.5, -0.5, -1.5]
    assert loaded.bounds_max.tolist() == [0.5, 0.5, 1.5]


def test_load_mesh_repairs_open_box():
    work = Path(".vvox-runtime/test-mesh-repair")
    work.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[0] = False
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    mesh_path = work / "open-box.stl"
    mesh.export(mesh_path)

    loaded = load_mesh(mesh_path)
    report = loaded.repair_report

    assert "non_watertight" in report.issues_found
    assert "open_boundaries" in report.issues_found
    assert report.repair_succeeded
    assert report.final.watertight
    assert "non_watertight" in report.fixed_issues
    assert report.remaining_issues == ()
    assert report.fix_counts["boundary_edges_closed"] > 0


def test_load_mesh_reports_irreparable_mesh():
    work = Path(".vvox-runtime/test-mesh-failure")
    work.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        process=False,
    )
    mesh_path = work / "single-triangle.stl"
    mesh.export(mesh_path)

    with pytest.raises(InvalidMeshError) as exc_info:
        load_mesh(mesh_path)

    report = exc_info.value.repair_report
    assert report is not None
    assert not report.repair_succeeded
    assert "non_watertight" in report.issues_found
    assert "non_watertight" in report.remaining_issues


def test_load_mesh_reports_missing_optional_pymeshfix(monkeypatch):
    work = Path(".vvox-runtime/test-mesh-missing-repair")
    work.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        process=False,
    )
    mesh_path = work / "missing-repair.stl"
    mesh.export(mesh_path)

    def _missing_meshfix(*args, **kwargs):
        raise ImportError("pymeshfix is not installed")

    monkeypatch.setattr(mesh_module, "_apply_meshfix", _missing_meshfix)

    with pytest.raises(InvalidMeshError) as exc_info:
        load_mesh(mesh_path)

    report = exc_info.value.repair_report
    assert report is not None
    assert report.attempted_repair
    assert report.repair_backend == "pymeshfix"
    assert any(
        "pymeshfix is unavailable" in action.detail
        for action in report.actions
        if action.name == "meshfix_repair"
    )
    assert any("pymeshfix is not installed" in note for note in report.notes)
