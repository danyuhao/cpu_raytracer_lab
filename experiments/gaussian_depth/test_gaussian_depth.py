import numpy as np
import pytest

import gaussian_depth as gd

CENTER = gd.Camera(position=(0.0, 0.0, -4.0))


def test_covariance_is_r_s2_rt():
    r = gd.rotation((1.0, 2.0, 3.0), 50.0)
    g = gd.make_gaussians([(0, 0, 0)], [(1.0, 2.0, 3.0)], [r], [gd.RED])
    np.testing.assert_allclose(g.covariances()[0], r @ np.diag([1.0, 4.0, 9.0]) @ r.T, atol=1e-12)


def test_rotation_and_frame_are_orthonormal():
    for m in (gd.rotation((0.3, -1.0, 0.2), 73.0), gd.frame_from_axis((1.0, 0.0, -1.0))):
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(m), 1.0)


def test_mean_projection_hits_pixel_ray():
    rays = CENTER.pixel_rays()
    pixels = [(0, 0), (37, 101), (239, 179)]
    means = [np.asarray(CENTER.position) + 3.0 * rays[j, i] for i, j in pixels]
    xy = CENTER.to_screen(CENTER.to_camera(means))
    np.testing.assert_allclose(xy, [(i + 0.5, j + 0.5) for i, j in pixels], atol=1e-9)


def test_axis_aligned_gaussian_on_axis_projects_to_scaled_diagonal():
    g = gd.make_gaussians([(0.0, 0.0, 1.0)], [(0.4, 0.1, 0.7)], [np.eye(3)], [gd.RED])
    cov = gd.project_ewa(g, CENTER).cov2d[0]
    k = (CENTER.focal / 5.0) ** 2
    np.testing.assert_allclose(cov, k * np.diag([0.4**2, 0.1**2]), atol=1e-9)


def test_ewa_matches_monte_carlo_projection():
    """透视在中心附近近似线性，线性变换后的高斯仍是高斯 -> 椭圆。"""
    g = gd.make_gaussians([(0.6, -0.4, 2.0)], [(0.08, 0.03, 0.05)], [gd.rotation((1.0, 1.0, 0.0), 40.0)], [gd.RED])
    rng = np.random.default_rng(0)
    samples = rng.multivariate_normal(g.means[0], g.covariances()[0], size=200_000)
    xy = CENTER.to_screen(CENTER.to_camera(samples))
    np.testing.assert_allclose(gd.project_ewa(g, CENTER).cov2d[0], np.cov(xy.T), rtol=0.03)


def test_circles_are_isotropic_and_ellipses_are_not():
    g = gd.overlap_scene()
    circle = gd.project_circles(g, gd.VIEW_A).cov2d
    np.testing.assert_allclose(circle[:, 0, 1], 0.0)
    np.testing.assert_allclose(circle[:, 0, 0], circle[:, 1, 1])
    eig = np.linalg.eigvalsh(gd.project_ewa(g, gd.VIEW_A).cov2d)
    assert np.all(eig[:, 1] / eig[:, 0] > 2.0)


def test_rendered_footprint_second_moments_match_cov2d():
    g = gd.make_gaussians([(0.1, 0.05, 1.0)], [(0.35, 0.12, 0.2)], [gd.rotation((0.2, 0.5, 1.0), 30.0)], [gd.RED])
    g.opacities[:] = 1e-3  # 远低于 ALPHA_MAX，alpha 与高斯权重成正比
    splat = gd.project_ewa(g, CENTER)
    weight = gd.splat_alphas(splat, g.opacities, CENTER)[0]
    u, v = CENTER.pixel_grid()
    d = np.stack([u - splat.xy[0, 0], v - splat.xy[0, 1]], axis=-1)
    moments = np.einsum("hw,hwi,hwj->ij", weight, d, d) / weight.sum()
    np.testing.assert_allclose(moments, splat.cov2d[0], rtol=0.02, atol=0.5)


def test_single_gaussian_composites_over_background():
    g = gd.make_gaussians([(0.0, 0.0, 0.0)], [(0.3, 0.3, 0.3)], [np.eye(3)], [(1.0, 0.5, 0.25)], opacity=0.6)
    image = gd.render(g, CENTER)
    alphas = gd.splat_alphas(gd.project_ewa(g, CENTER), g.opacities, CENTER)[0]
    expected = alphas[..., None] * g.colors[0] + (1.0 - alphas[..., None]) * gd.BACKGROUND
    np.testing.assert_allclose(image, expected, atol=1e-12)
    assert np.isclose(alphas.max(), 0.6, atol=0.01)


def test_two_layer_composite_formula():
    alphas = np.array([[[0.5]], [[0.4]]])
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out = gd.composite(alphas, colors, np.array([0, 1]), background=(0.0, 0.0, 0.0))
    np.testing.assert_allclose(out[0, 0], [0.5, 0.0, 0.5 * 0.4])


def test_depth_order_reverses_when_camera_moves_to_other_side():
    g = gd.overlap_scene()
    assert gd.center_depth_order(gd.project_ewa(g, gd.VIEW_A)).tolist() == [0, 1]
    assert gd.center_depth_order(gd.project_ewa(g, gd.VIEW_B)).tolist() == [1, 0]


def test_overlap_turns_from_red_to_blue():
    g = gd.overlap_scene()
    mask_a, mask_b = gd.overlap_mask(g, gd.VIEW_A), gd.overlap_mask(g, gd.VIEW_B)
    assert mask_a.sum() > 100 and mask_b.sum() > 100
    a = gd.mean_color(gd.render(g, gd.VIEW_A), mask_a)
    b = gd.mean_color(gd.render(g, gd.VIEW_B), mask_b)
    assert a[0] > a[2] + 0.2
    assert b[2] > b[0] + 0.2


def test_input_order_does_not_matter_but_sort_order_does():
    g = gd.overlap_scene()
    flipped = gd.make_gaussians(g.means[::-1], g.scales[::-1], g.rotations[::-1], g.colors[::-1])
    np.testing.assert_allclose(gd.render(g, gd.VIEW_A), gd.render(flipped, gd.VIEW_A), atol=1e-12)
    mask = gd.overlap_mask(g, gd.VIEW_A)
    rev = gd.mean_color(gd.render(g, gd.VIEW_A, order="reversed"), mask)
    assert rev[2] > rev[0] + 0.2


def test_ray_peak_depth_of_isotropic_gaussian_is_closest_approach():
    g = gd.make_gaussians([(0.3, -0.2, 1.0)], [(0.2, 0.2, 0.2)], [np.eye(3)], [gd.RED])
    t = gd.ray_peak_depth(g, CENTER)[0]
    rays = CENTER.pixel_rays()
    rel = g.means[0] - np.asarray(CENTER.position)
    np.testing.assert_allclose(t, rays @ rel, atol=1e-12)


def test_center_sort_is_wrong_where_crossing_gaussians_swap():
    x = gd.crossing_scene()
    assert gd.center_depth_order(gd.project_ewa(x, gd.VIEW_A)).tolist() == [0, 1]
    peak = gd.ray_peak_depth(x, gd.VIEW_A)
    mask = gd.overlap_mask(x, gd.VIEW_A)
    u = gd.VIEW_A.pixel_grid()[0]
    left, right = mask & (u < gd.WIDTH / 2 - 10), mask & (u > gd.WIDTH / 2 + 10)
    assert np.all(peak[0][left] < peak[1][left])
    assert np.all(peak[1][right] < peak[0][right])
    center = gd.mean_color(gd.render(x, gd.VIEW_A, order="center"), right)
    pixel = gd.mean_color(gd.render(x, gd.VIEW_A, order="pixel"), right)
    assert center[0] > center[2] + 0.2
    assert pixel[2] > pixel[0] + 0.2


def test_gaussian_behind_camera_is_rejected():
    g = gd.make_gaussians([(0.0, 0.0, -6.0)], [(0.1, 0.1, 0.1)], [np.eye(3)], [gd.RED])
    with pytest.raises(ValueError):
        gd.project_ewa(g, CENTER)


def test_main_writes_png_and_passes_checks(tmp_path):
    out = tmp_path / "compare.png"
    gd.main(["--output", str(out)])
    data = out.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = np.frombuffer(data[16:24], dtype=">u4")
    assert (width, height) == (3 * gd.WIDTH + 4 * gd.GUTTER, 2 * gd.HEIGHT + 3 * gd.GUTTER)
