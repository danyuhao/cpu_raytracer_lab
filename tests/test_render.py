import struct
import zlib

import numpy as np
import pytest

import render
from src.png import PNG_SIGNATURE, encode_png
from src.raytracer import Camera, Sphere, render as render_scene, shadow_mask, trace

UP = np.array([[0.0, 1.0, 0.0]])


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == PNG_SIGNATURE
    pos, idat, width, height = 8, b"", None, None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            width, height = struct.unpack(">II", body[:8])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width * 3 + 1)
    assert np.all(rows[:, 0] == 0)
    return rows[:, 1:].reshape(height, width, 3)


def test_shadow_ray_blocked_by_sphere_between_point_and_light():
    blocker = [Sphere(center=(0, 2, 0), radius=0.5, color=(1, 1, 1))]
    assert shadow_mask(blocker, np.zeros((1, 3)), UP, (0, 5, 0))[0]


def test_shadow_ray_not_blocked_when_sphere_is_beyond_light():
    beyond = [Sphere(center=(0, 8, 0), radius=0.5, color=(1, 1, 1))]
    assert not shadow_mask(beyond, np.zeros((1, 3)), UP, (0, 5, 0))[0]


def test_shadow_ray_not_blocked_when_sphere_is_off_axis():
    aside = [Sphere(center=(3, 2, 0), radius=0.5, color=(1, 1, 1))]
    assert not shadow_mask(aside, np.zeros((1, 3)), UP, (0, 5, 0))[0]


def test_default_scene_casts_shadows_on_ground():
    scene = render.build_scene()
    light = np.asarray(scene.light.position)
    for sphere in scene.objects[:2]:
        center = np.asarray(sphere.center, dtype=float)
        # Project the sphere center away from the light onto the ground (y = 0).
        d = center - light
        ground_point = light + d * (light[1] / (light[1] - center[1]))
        assert shadow_mask(scene.objects, ground_point[None], UP, light)[0]


def test_default_render_has_expected_size_and_content():
    image = render_scene(render.build_scene(), 400, 300)
    assert image.shape == (300, 400, 3)
    assert image.dtype == np.uint8
    r, g, b = (image[..., i].astype(int) for i in range(3))
    assert np.count_nonzero((r > 2 * g) & (r > 2 * b)) > 1000  # red sphere
    assert np.count_nonzero((b > 2 * r) & (b > 2 * g)) > 1000  # blue sphere
    shadow = np.round(np.array(render.GROUND) * render.build_scene().ambient * 255)
    assert np.count_nonzero(np.all(image == shadow, axis=-1)) > 1000  # ground shadow


def test_png_round_trip():
    image = np.random.default_rng(1).integers(0, 256, size=(7, 5, 3), dtype=np.uint8)
    np.testing.assert_array_equal(_decode_png(encode_png(image)), image)


def test_main_writes_400x300_png(tmp_path):
    out = tmp_path / "output.png"
    render.main(["--output", str(out)])
    data = out.read_bytes()
    assert data[:8] == PNG_SIGNATURE
    assert struct.unpack(">II", data[16:24]) == (400, 300)
    assert _decode_png(data).shape == (300, 400, 3)


def test_empty_scene_renders_background():
    scene = render.build_scene()
    scene.objects = []
    image = render_scene(scene, 8, 6)
    expected = np.round(np.array(scene.background) * 255).astype(np.uint8)
    assert np.all(image == expected)


def test_camera_up_parallel_to_view_direction_raises():
    camera = Camera(position=(0, 5, 0), look_at=(0, 0, 0))
    with pytest.raises(ValueError):
        camera.generate_rays(4, 3)


def test_trace_accepts_single_shared_origin():
    scene = render.build_scene()
    origins, directions = scene.camera.generate_rays(8, 6)
    directions = directions.reshape(-1, 3)
    shared = trace(scene, np.asarray(scene.camera.position, dtype=float), directions)
    np.testing.assert_array_equal(shared, trace(scene, origins.reshape(-1, 3), directions))


def test_camera_accepts_short_up_vector():
    camera = Camera(position=(0, 1, -1), look_at=(0, 1, 0), up=(0, 1e-7, 0))
    _, directions = camera.generate_rays(4, 3)
    _, expected = Camera(position=(0, 1, -1), look_at=(0, 1, 0)).generate_rays(4, 3)
    np.testing.assert_allclose(directions, expected)


def test_cube_scene_renders_cube_and_its_shadow():
    scene = render.build_cube_scene()
    image = render_scene(scene, 400, 300)
    r, g, b = (image[..., i].astype(int) for i in range(3))
    assert np.count_nonzero((g > 2 * r) & (g > 2 * b)) > 1000
    shadow = np.round(np.array(render.GROUND) * scene.ambient * 255)
    assert np.count_nonzero(np.all(image == shadow, axis=-1)) > 500
