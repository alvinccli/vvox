from __future__ import annotations

import numpy as np
import trimesh

import vvox.robust as robust
from vvox.robust import exact_grid


def _box_triangles(minimum, maximum, *, reverse=False):
    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    mesh = trimesh.creation.box(extents=maximum - minimum)
    mesh.apply_translation((minimum + maximum) / 2.0)
    triangles = np.asarray(mesh.triangles, dtype=np.float32)
    return triangles[:, ::-1] if reverse else triangles


def test_exact_oracle_includes_centers_on_all_box_boundaries():
    triangles = _box_triangles((0.5, 0.5, 0.5), (2.5, 2.5, 2.5))

    result = exact_grid(triangles, (4, 4, 4))

    expected = np.zeros((4, 4, 4), dtype=np.uint8)
    expected[:3, :3, :3] = 1
    np.testing.assert_array_equal(result, expected)


def test_exact_oracle_is_invariant_to_triangle_order_and_winding_reversal():
    triangles = _box_triangles((0.25, 0.25, 0.25), (3.25, 3.25, 3.25))
    permutation = np.random.default_rng(42).permutation(len(triangles))

    reference = exact_grid(triangles, (4, 4, 4))
    permuted = exact_grid(triangles[permutation], (4, 4, 4))
    reversed_winding = exact_grid(triangles[:, ::-1], (4, 4, 4))

    np.testing.assert_array_equal(permuted, reference)
    np.testing.assert_array_equal(reversed_winding, reference)


def test_nonzero_winding_keeps_overlapping_outward_components_filled():
    first = _box_triangles((0.25, 0.25, 0.25), (2.75, 2.75, 2.75))
    second = _box_triangles((1.25, 0.25, 0.25), (3.75, 2.75, 2.75))

    result = exact_grid(np.concatenate((first, second)), (5, 4, 4))

    expected = np.zeros((4, 4, 5), dtype=np.uint8)
    expected[:3, :3, :4] = 1
    np.testing.assert_array_equal(result, expected)


def test_reversed_nested_component_creates_a_cavity_but_keeps_boundary():
    outer = _box_triangles((0.5, 0.5, 0.5), (4.5, 4.5, 4.5))
    inner = _box_triangles((1.5, 1.5, 1.5), (3.5, 3.5, 3.5), reverse=True)

    result = exact_grid(np.concatenate((outer, inner)), (6, 6, 6))

    expected = np.zeros((6, 6, 6), dtype=np.uint8)
    expected[:5, :5, :5] = 1
    expected[2, 2, 2] = 0
    np.testing.assert_array_equal(result, expected)


def test_float64_python_fallback_works_without_numba(monkeypatch):
    triangles = _box_triangles((0.25, 0.25, 0.25), (2.75, 2.75, 2.75))
    monkeypatch.setattr(robust, "_compiled_float64_batch", lambda: None)

    resolved, float64_count, exact_count = robust.resolve_columns_robustly(
        triangles, [5], (4, 4, 4)
    )

    assert resolved == {5: [(0, 2)]}
    assert float64_count == 1
    assert exact_count == 0
