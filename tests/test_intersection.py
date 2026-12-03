import numpy as np
import pytest

from src.raytracer import intersect_plane, intersect_sphere, normalize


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
