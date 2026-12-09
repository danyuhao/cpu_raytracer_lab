import numpy as np
import pytest

import render
from src import gaussian_splatting as gs
from src import raytracer as rt

BG = (0.0, 0.0, 0.0)


def _single(means, colors, sigma=2.0):
    """Isotropic camera-facing Gaussians with the given world sigma."""
    n = len(means)
    return gs.Gaussians(
        means=np.asarray(means, dtype=float),
        scales=np.full((n, 3), sigma),
        rotations=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
        colors=np.asarray(colors, dtype=float),
        opacities=np.ones(n),
    )


CAMERA = rt.Camera(position=(0.0, 0.0, 0.0), look_at=(0.0, 0.0, 1.0))


def test_covariance_is_r_s2_rt():
    rotation = rt.yaw_matrix(30.0)
    g = gs.Gaussians(np.zeros((1, 3)), np.array([[1.0, 2.0, 3.0]]), rotation[None], np.zeros((1, 3)), np.ones(1))
    expected = rotation @ np.diag([1.0, 4.0, 9.0]) @ rotation.T
    np.testing.assert_allclose(g.covariances()[0], expected)


def test_tangent_frames_are_orthonormal_with_normal_last():
    normals = rt.normalize(np.random.default_rng(0).normal(size=(50, 3)))
    frames = gs.tangent_frames(normals)
    np.testing.assert_allclose(frames @ np.transpose(frames, (0, 2, 1)), np.broadcast_to(np.eye(3), frames.shape), atol=1e-12)
    np.testing.assert_allclose(frames[:, :, 2], normals)


def test_sphere_samples_lie_on_surface():
    sphere = rt.Sphere(center=(1.0, 2.0, 3.0), radius=0.5, color=(1, 1, 1))
    points, normals, _ = gs.sample_sphere(sphere, 0.05)
    assert len(points) == int(np.ceil(4 * np.pi * 0.25 / 0.05**2))
    np.testing.assert_allclose(np.linalg.norm(points - sphere.center, axis=-1), 0.5)
    np.testing.assert_allclose(points, np.asarray(sphere.center) + 0.5 * normals)


def test_box_samples_lie_on_surface_with_outward_normals():
    box = rt.Box(center=(0.0, 0.6, 3.0), size=(1.2, 0.8, 1.0), color=(1, 1, 1), yaw_deg=30.0)
    points, normals, _ = gs.sample_box(box, 0.1)
    local = (points - box.center) @ box.rotation
    np.testing.assert_allclose(np.max(np.abs(local) / (np.asarray(box.size) / 2), axis=-1), 1.0)
    np.testing.assert_allclose(normals, box.normal_at(points), atol=1e-12)


def test_plane_samples_lie_on_plane_and_thin_out_with_distance():
    plane = rt.Plane(point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), color=(1, 1, 1))
    points, _, steps = gs.sample_plane(plane, 0.05, focus=(0.0, 1.4, 0.0), radius=50.0, near=1.5)
    np.testing.assert_allclose(points[:, 1], 0.0, atol=1e-12)
    dist = np.linalg.norm(points[:, [0, 2]], axis=-1)
    assert dist.max() < 50.0
    np.testing.assert_allclose(steps[dist < 1.0], 0.05)
    assert steps[dist > 40].min() > 1.0


def test_projection_matches_ray_tracer_pixel_mapping():
    camera = render.build_scene().camera
    _, directions = camera.generate_rays(40, 30)
    pixels = [(0, 0), (12, 7), (39, 29)]
    means = [np.asarray(camera.position) + 3.0 * directions[j, i] for i, j in pixels]
    proj = gs.project(_single(means, np.zeros((3, 3)), 0.01), camera, 40, 30)
    np.testing.assert_allclose(proj.xy, [(i + 0.5, j + 0.5) for i, j in pixels], atol=1e-9)
    np.testing.assert_allclose(proj.depth, 3.0 * directions[[0, 7, 29], [0, 12, 39]] @ camera.basis()[2])


def test_gaussians_behind_camera_are_culled():
    proj = gs.project(_single([[0, 0, -5], [0, 0, 5]], np.zeros((2, 3))), CAMERA, 32, 32)
    np.testing.assert_array_equal(proj.index, [1])


def test_single_gaussian_composites_over_background():
    g = _single([[0.0, 0.0, 10.0]], [[1.0, 0.5, 0.25]], sigma=0.5)
    bg = (0.0, 0.0, 1.0)
    image = gs.rasterize(gs.project(g, CAMERA, 32, 32), g.colors, g.opacities, 32, 32, bg)
    # The splat's center falls on the corner shared by pixels 15 and 16.
    center = image[15, 15]
    alpha = center[0]
    assert 0.85 < alpha <= gs.ALPHA_MAX
    np.testing.assert_allclose(center, alpha * g.colors[0] + (1 - alpha) * np.asarray(bg))
    np.testing.assert_allclose(image[0, 0], bg)


def test_nearer_gaussian_wins_regardless_of_input_order():
    g = _single([[0.0, 0.0, 10.0], [0.0, 0.0, 5.0]], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], sigma=1.0)
    image = gs.rasterize(gs.project(g, CAMERA, 32, 32), g.colors, g.opacities, 32, 32, BG)
    assert image[15, 15, 0] > 0.95 and image[15, 15, 2] < 0.05


def test_empty_scene_renders_background():
    scene = render.build_scene()
    scene.objects = []
    image = gs.render(scene, 20, 10)
    np.testing.assert_array_equal(image, np.broadcast_to(rt.to_uint8(scene.background), (10, 20, 3)))


@pytest.mark.parametrize("build", [render.build_scene, render.build_cube_scene])
def test_splat_render_matches_ray_tracer(build):
    scene = build()
    ref = rt.render(scene, 400, 300).astype(float)
    img = gs.render(scene, 400, 300).astype(float)
    assert img.shape == ref.shape
    psnr = 10 * np.log10(255.0**2 / np.mean((ref - img) ** 2))
    assert psnr > 25.0
