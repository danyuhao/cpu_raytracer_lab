import numpy as np
import pytest

from src.raytracer import Box, intersect_box, intersect_plane, intersect_sphere, normalize, yaw_matrix


def test_normalize_returns_unit_vectors():
    v = normalize([[3.0, 4.0, 0.0], [0.0, 0.0, -2.0]])
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1.0)
    np.testing.assert_allclose(v[0], [0.6, 0.8, 0.0])


def test_sphere_head_on_hit_returns_near_root():
    t = intersect_sphere([0, 0, -5], [0, 0, 1], center=[0, 0, 0], radius=1.0)
    assert t == pytest.approx(4.0)


def test_sphere_miss_returns_inf():
    assert np.isinf(intersect_sphere([0, 0, -5], [0, 1, 0], [0, 0, 0], 1.0))


def test_sphere_tangent_ray_touches_once():
    t = intersect_sphere([1, 0, -5], [0, 0, 1], [0, 0, 0], 1.0)
    assert t == pytest.approx(5.0)


def test_sphere_origin_inside_returns_far_root():
    t = intersect_sphere([0, 0, 0], [0, 0, 1], [0, 0, 0], 2.0)
    assert t == pytest.approx(2.0)


def test_sphere_behind_ray_is_not_hit():
    assert np.isinf(intersect_sphere([0, 0, 5], [0, 0, 1], [0, 0, 0], 1.0))


def test_sphere_unnormalized_direction_uses_ray_parameter():
    t = intersect_sphere([0, 0, -5], [0, 0, 2], [0, 0, 0], 1.0)
    assert t == pytest.approx(2.0)


def test_sphere_batch_hit_points_lie_on_surface():
    rng = np.random.default_rng(0)
    center, radius = np.array([0.5, -0.2, 3.0]), 1.3
    targets = center + normalize(rng.normal(size=(500, 3))) * radius * 0.99
    origins = np.zeros((500, 3))
    directions = normalize(targets - origins)
    t = intersect_sphere(origins, directions, center, radius)
    assert t.shape == (500,)
    assert np.all(np.isfinite(t))
    points = origins + t[:, None] * directions
    np.testing.assert_allclose(np.linalg.norm(points - center, axis=-1), radius, rtol=1e-9)


def test_plane_hit_at_45_degrees():
    t = intersect_plane([0, 1, 0], normalize([0, -1, 1]), point=[0, 0, 0], normal=[0, 1, 0])
    assert t == pytest.approx(np.sqrt(2.0))


def test_plane_is_two_sided():
    t = intersect_plane([0, -1, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0])
    assert t == pytest.approx(1.0)


def test_plane_parallel_ray_misses():
    assert np.isinf(intersect_plane([0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]))


def test_plane_behind_ray_misses():
    assert np.isinf(intersect_plane([0, 1, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0]))


def test_plane_batch_shape_and_values():
    origins = np.array([[0, 2, 0], [5, 3, -1], [0, 1, 0]], dtype=float)
    directions = np.array([[0, -1, 0], [0, -1, 0], [0, 1, 0]], dtype=float)
    t = intersect_plane(origins, directions, [0, 0, 0], [0, 1, 0])
    np.testing.assert_allclose(t, [2.0, 3.0, np.inf])


HALF = np.array([1.0, 1.0, 1.0])


def test_box_head_on_hit():
    assert intersect_box([0, 0, -5], [0, 0, 1], [0, 0, 0], HALF) == pytest.approx(4.0)


def test_box_miss_returns_inf():
    assert np.isinf(intersect_box([0, 2, -5], [0, 0, 1], [0, 0, 0], HALF))


def test_box_axis_parallel_ray_outside_slab_misses():
    assert np.isinf(intersect_box([1.5, 0, -5], [0, 0, 1], [0, 0, 0], HALF))


def test_box_origin_inside_returns_exit():
    assert intersect_box([0, 0, 0], [1, 0, 0], [0, 0, 0], HALF) == pytest.approx(1.0)


def test_box_behind_ray_is_not_hit():
    assert np.isinf(intersect_box([0, 0, 5], [0, 0, 1], [0, 0, 0], HALF))


def test_box_rotated_45_degrees_is_hit_at_edge():
    t = intersect_box([0, 0, -5], [0, 0, 1], [0, 0, 0], HALF, yaw_matrix(45.0))
    assert t == pytest.approx(5.0 - np.sqrt(2.0))


def test_box_batch_hit_points_lie_on_surface_with_face_normals():
    box = Box(center=(0.3, 0.5, 4.0), size=(1.0, 0.6, 1.4), color=(1, 1, 1), yaw_deg=30.0)
    rng = np.random.default_rng(0)
    half = np.asarray(box.size) / 2
    targets = np.asarray(box.center) + (rng.uniform(-0.9, 0.9, size=(500, 3)) * half) @ box.rotation.T
    origins = np.zeros((500, 3))
    directions = normalize(targets - origins)
    t = box.intersect(origins, directions)
    assert np.all(np.isfinite(t))
    points = origins + t[:, None] * directions
    local = (points - box.center) @ box.rotation
    np.testing.assert_allclose(np.max(np.abs(local) / half, axis=-1), 1.0, rtol=1e-9)
    normals = box.normal_at(points)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0)
    assert np.all(np.sum(normals * directions, axis=-1) < 0)  # front faces seen from the origin
