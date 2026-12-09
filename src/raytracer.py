"""Minimal vectorized CPU ray tracer: spheres, planes, boxes, one point light with hard shadows.

All ray functions take arrays of shape (..., 3) and broadcast over the leading axes.
A returned distance of ``np.inf`` means "no hit".
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

EPSILON = 1e-6
SHADOW_BIAS = 1e-4


def normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _dot(a, b) -> np.ndarray:
    return np.sum(a * b, axis=-1)


def intersect_sphere(origins, directions, center, radius) -> np.ndarray:
    """Smallest t > EPSILON with |o + t*d - center| == radius, else inf."""
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    oc = o - np.asarray(center, dtype=np.float64)
    a = _dot(d, d)
    b = 2.0 * _dot(oc, d)
    c = _dot(oc, oc) - radius * radius
    disc = b * b - 4.0 * a * c
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t_near = (-b - sqrt_disc) / (2.0 * a)
    t_far = (-b + sqrt_disc) / (2.0 * a)
    t = np.where(t_near > EPSILON, t_near, np.where(t_far > EPSILON, t_far, np.inf))
    return np.where(disc >= 0.0, t, np.inf)


def intersect_plane(origins, directions, point, normal) -> np.ndarray:
    """t > EPSILON where the ray meets the (two-sided) plane, else inf."""
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    denom = _dot(d, n)
    parallel = np.abs(denom) < EPSILON
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _dot(np.asarray(point, dtype=np.float64) - o, n) / np.where(parallel, 1.0, denom)
    return np.where(~parallel & (t > EPSILON), t, np.inf)


def yaw_matrix(yaw_deg: float) -> np.ndarray:
    """Rotation about +y; columns are the box's local x, y, z axes in world space."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def intersect_box(origins, directions, center, half_size, rotation=np.eye(3)) -> np.ndarray:
    """Slab test for an oriented box; ``rotation`` columns are the box axes in world space."""
    rotation = np.asarray(rotation, dtype=np.float64)
    o = (np.asarray(origins, dtype=np.float64) - np.asarray(center, dtype=np.float64)) @ rotation
    d = np.asarray(directions, dtype=np.float64) @ rotation
    h = np.asarray(half_size, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-h - o) * inv
        t2 = (h - o) * inv
    # fmin/fmax ignore the NaN produced by 0 * inf (ray parallel to and on a slab face).
    t_near = np.fmax.reduce(np.fmin(t1, t2), axis=-1)
    t_far = np.fmin.reduce(np.fmax(t1, t2), axis=-1)
    t = np.where(t_near > EPSILON, t_near, np.where(t_far > EPSILON, t_far, np.inf))
    return np.where(t_far >= t_near, t, np.inf)


@dataclass
class Sphere:
    center: Sequence[float]
    radius: float
    color: Sequence[float]

    def intersect(self, origins, directions):
        return intersect_sphere(origins, directions, self.center, self.radius)

    def normal_at(self, points):
        return normalize(points - np.asarray(self.center, dtype=np.float64))


@dataclass
class Plane:
    point: Sequence[float]
    normal: Sequence[float]
    color: Sequence[float]

    def intersect(self, origins, directions):
        return intersect_plane(origins, directions, self.point, self.normal)

    def normal_at(self, points):
        return np.broadcast_to(normalize(self.normal), points.shape)


@dataclass
class Box:
    center: Sequence[float]
    size: Sequence[float]
    color: Sequence[float]
    yaw_deg: float = 0.0

    @property
    def rotation(self) -> np.ndarray:
        return yaw_matrix(self.yaw_deg)

    def intersect(self, origins, directions):
        half = np.asarray(self.size, dtype=np.float64) / 2.0
        return intersect_box(origins, directions, self.center, half, self.rotation)

    def normal_at(self, points):
        local = (points - np.asarray(self.center, dtype=np.float64)) @ self.rotation
        ratio = local / (np.asarray(self.size, dtype=np.float64) / 2.0)
        axis = np.argmax(np.abs(ratio), axis=-1)
        n_local = np.zeros_like(local)
        np.put_along_axis(n_local, axis[..., None], np.sign(np.take_along_axis(ratio, axis[..., None], -1)), -1)
        return n_local @ self.rotation.T


@dataclass
class PointLight:
    position: Sequence[float]
    intensity: float = 1.0


@dataclass
class Camera:
    position: Sequence[float]
    look_at: Sequence[float]
    up: Sequence[float] = (0.0, 1.0, 0.0)
    fov_deg: float = 60.0

    def basis(self):
        """Return the orthonormal (right, up, forward) camera axes in world space."""
        pos = np.asarray(self.position, dtype=np.float64)
        forward = normalize(np.asarray(self.look_at, dtype=np.float64) - pos)
        right = np.cross(self.up, forward)
        if np.linalg.norm(right) <= EPSILON * np.linalg.norm(self.up):
            raise ValueError("camera up vector must not be parallel to the view direction")
        right = normalize(right)
        return right, np.cross(forward, right), forward

    def generate_rays(self, width: int, height: int):
        """Return (origins, directions), each (height, width, 3); row 0 is the top of the image."""
        pos = np.asarray(self.position, dtype=np.float64)
        right, up, forward = self.basis()
        scale = np.tan(np.radians(self.fov_deg) / 2.0)
        aspect = width / height
        xs = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * aspect * scale
        ys = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * scale
        px, py = np.meshgrid(xs, ys)
        directions = normalize(px[..., None] * right + py[..., None] * up + forward)
        origins = np.broadcast_to(pos, directions.shape)
        return origins, directions


@dataclass
class Scene:
    objects: List[object]
    light: PointLight
    camera: Camera
    ambient: float = 0.1
    background: Sequence[float] = (0.6, 0.75, 0.95)


def nearest_hit(objects, origins, directions):
    """Return (t, index) of the closest object per ray; index is -1 on a miss."""
    if not objects:
        t = np.full(np.shape(directions)[:-1], np.inf)
        return t, np.full(t.shape, -1)
    ts = np.stack([obj.intersect(origins, directions) for obj in objects])
    index = np.argmin(ts, axis=0)
    t = np.take_along_axis(ts, index[None], axis=0)[0]
    return t, np.where(np.isfinite(t), index, -1)


def shadow_mask(objects, points, normals, light_position) -> np.ndarray:
    """True where the segment from the point to the light is blocked by any object."""
    to_light = np.asarray(light_position, dtype=np.float64) - points
    dist = np.linalg.norm(to_light, axis=-1)
    origins = points + normals * SHADOW_BIAS
    directions = to_light / dist[..., None]
    blocked = np.zeros(dist.shape, dtype=bool)
    for obj in objects:
        blocked |= obj.intersect(origins, directions) < dist
    return blocked


def shade(scene: Scene, points, normals, base) -> np.ndarray:
    """Ambient + Lambert diffuse with hard shadows from the scene's point light."""
    to_light = normalize(np.asarray(scene.light.position, dtype=np.float64) - points)
    diffuse = np.maximum(_dot(normals, to_light), 0.0) * scene.light.intensity
    lit = ~shadow_mask(scene.objects, points, normals, scene.light.position)
    return base * (scene.ambient + (lit * diffuse)[:, None])


def to_uint8(colors) -> np.ndarray:
    return np.round(np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)


def trace(scene: Scene, origins, directions) -> np.ndarray:
    """Shade a flat batch of rays (N, 3) and return linear RGB colors (N, 3) in [0, inf)."""
    directions = np.asarray(directions, dtype=np.float64)
    origins = np.broadcast_to(np.asarray(origins, dtype=np.float64), directions.shape)
    colors = np.tile(np.asarray(scene.background, dtype=np.float64), (len(directions), 1))
    t, index = nearest_hit(scene.objects, origins, directions)
    hit = index >= 0
    if not np.any(hit):
        return colors
    points = origins[hit] + t[hit, None] * directions[hit]
    hit_index = index[hit]
    normals = np.empty_like(points)
    base = np.empty_like(points)
    for i, obj in enumerate(scene.objects):
        sel = hit_index == i
        normals[sel] = obj.normal_at(points[sel])
        base[sel] = obj.color
    # Two-sided surfaces: make normals face the incoming ray.
    normals = np.where(_dot(normals, directions[hit])[:, None] > 0.0, -normals, normals)

    colors[hit] = shade(scene, points, normals, base)
    return colors


def render(scene: Scene, width: int = 400, height: int = 300) -> np.ndarray:
    """Render the scene to an (height, width, 3) uint8 RGB image."""
    origins, directions = scene.camera.generate_rays(width, height)
    colors = trace(scene, origins.reshape(-1, 3), directions.reshape(-1, 3))
    return to_uint8(colors).reshape(height, width, 3)
