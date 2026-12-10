"""3D Gaussian Splatting renderer (NumPy, CPU).

There is no training step: each scene object's surface is sampled into flat anisotropic
3D Gaussians whose color is baked with the ray tracer's lighting (``shade``: ambient +
Lambert + hard shadows). Rendering follows Kerbl et al. 2023: EWA projection of every
covariance to screen space, 16x16 tile binning, per-tile front-to-back depth sort and
alpha compositing.
"""

from dataclasses import dataclass

import numpy as np

from src.raytracer import Box, Plane, Scene, Sphere, normalize, shade, to_uint8

TILE = 16
ALPHA_MAX = 0.99
ALPHA_MIN = 1.0 / 255.0
T_MIN = 1e-4  # stop compositing a tile once every pixel is this opaque
CHUNK = 32  # Gaussians composited per vectorized step within a tile
LOW_PASS = 0.3  # screen-space dilation (pixels^2) that keeps sub-pixel splats visible
NEAR = 0.2
# Jacobian is evaluated with x/z, y/z clamped to 1.3x the frustum (as in the reference CUDA
# rasterizer) so the linearization of off-screen splats cannot blow up.
FRUSTUM_CLAMP = 1.3
# Tangent sigma relative to sample spacing; neighbours overlap enough to stay opaque.
SIGMA_PER_SPACING = 0.7
# Thickness of a surface splat relative to its tangent sigma.
FLATNESS = 0.05


@dataclass
class Gaussians:
    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3) standard deviations along the rotation's columns
    rotations: np.ndarray  # (N, 3, 3)
    colors: np.ndarray  # (N, 3) linear RGB
    opacities: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.means)

    def covariances(self) -> np.ndarray:
        m = self.rotations * self.scales[:, None, :]
        return m @ np.transpose(m, (0, 2, 1))


def tangent_frames(normals) -> np.ndarray:
    """(N, 3, 3) rotations whose columns are (tangent, bitangent, normal)."""
    normals = normalize(normals)
    helper = np.where(np.abs(normals[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    tangent = normalize(np.cross(helper, normals))
    return np.stack([tangent, np.cross(normals, tangent), normals], axis=-1)


def sample_sphere(sphere: Sphere, spacing: float):
    """Fibonacci-lattice points with roughly ``spacing`` between neighbours."""
    n = max(int(np.ceil(4.0 * np.pi * sphere.radius**2 / spacing**2)), 1)
    i = np.arange(n) + 0.5
    polar = np.arccos(1.0 - 2.0 * i / n)
    azimuth = np.pi * (1.0 + np.sqrt(5.0)) * i
    dirs = np.stack(
        [np.sin(polar) * np.cos(azimuth), np.cos(polar), np.sin(polar) * np.sin(azimuth)], axis=-1
    )
    return np.asarray(sphere.center) + sphere.radius * dirs, dirs, np.full(n, spacing)


def sample_box(box: Box, spacing: float):
    half = np.asarray(box.size, dtype=np.float64) / 2.0
    points, normals = [], []
    for axis in range(3):
        u_axis, v_axis = [a for a in range(3) if a != axis]
        nu = max(int(np.ceil(2 * half[u_axis] / spacing)), 1)
        nv = max(int(np.ceil(2 * half[v_axis] / spacing)), 1)
        u = (np.arange(nu) + 0.5) / nu * 2 * half[u_axis] - half[u_axis]
        v = (np.arange(nv) + 0.5) / nv * 2 * half[v_axis] - half[v_axis]
        uu, vv = (g.ravel() for g in np.meshgrid(u, v))
        for sign in (-1.0, 1.0):
            local = np.zeros((len(uu), 3))
            local[:, u_axis], local[:, v_axis], local[:, axis] = uu, vv, sign * half[axis]
            n_local = np.zeros(3)
            n_local[axis] = sign
            points.append(local)
            normals.append(np.broadcast_to(n_local, local.shape))
    rotation = box.rotation
    points = np.concatenate(points) @ rotation.T + np.asarray(box.center)
    normals = np.concatenate(normals) @ rotation.T
    return points, normals, np.full(len(points), spacing)


def sample_plane(plane: Plane, spacing: float, focus, radius: float, near: float):
    """Concentric rings around ``focus`` (projected on the plane).

    Ring spacing stays ``spacing`` within ``near`` of the focus and grows linearly beyond it,
    so distant ground (which covers few pixels) gets proportionally fewer, larger splats.
    """
    n = normalize(plane.normal)
    frame = tangent_frames(n[None])[0]
    focus = np.asarray(focus, dtype=np.float64)
    center = focus - np.dot(focus - np.asarray(plane.point), n) * n
    radii, steps = [], []
    r = spacing / 2.0
    while r < radius:
        step = spacing * max(1.0, r / near)
        radii.append(r)
        steps.append(step)
        r += step
    radii, steps = np.array(radii), np.array(steps)
    counts = np.maximum(np.ceil(2 * np.pi * radii / steps).astype(int), 6)
    ring = np.repeat(np.arange(len(radii)), counts)
    k = np.arange(len(ring)) - np.repeat(np.cumsum(counts) - counts, counts)
    angle = 2 * np.pi * (k + 0.5 * (ring % 2)) / counts[ring]
    rr = radii[ring]
    points = center + (rr * np.cos(angle))[:, None] * frame[:, 0] + (rr * np.sin(angle))[:, None] * frame[:, 1]
    return points, np.broadcast_to(n, points.shape), steps[ring]


def bake(scene: Scene, spacing: float = 0.03, plane_radius: float = 300.0, plane_near: float = 1.5) -> Gaussians:
    """Convert every scene object into surface Gaussians with baked direct lighting."""
    points, normals, steps, base = [], [], [], []
    for obj in scene.objects:
        if isinstance(obj, Sphere):
            p, n, s = sample_sphere(obj, spacing)
        elif isinstance(obj, Box):
            p, n, s = sample_box(obj, spacing)
        elif isinstance(obj, Plane):
            p, n, s = sample_plane(obj, spacing, scene.camera.position, plane_radius, plane_near)
        else:
            raise TypeError(f"cannot bake {type(obj).__name__}")
        points.append(p)
        normals.append(n)
        steps.append(s)
        base.append(np.broadcast_to(np.asarray(obj.color, dtype=np.float64), p.shape))
    if not points:
        empty = np.zeros((0, 3))
        return Gaussians(empty, empty, np.zeros((0, 3, 3)), empty, np.zeros(0))
    points, normals = np.concatenate(points), normalize(np.concatenate(normals))
    sigma = SIGMA_PER_SPACING * np.concatenate(steps)
    colors = shade(scene, points, normals, np.concatenate(base))
    return Gaussians(
        means=points,
        scales=np.stack([sigma, sigma, sigma * FLATNESS], axis=-1),
        rotations=tangent_frames(normals),
        colors=colors,
        opacities=np.ones(len(points)),
    )


@dataclass
class Projected:
    xy: np.ndarray  # (M, 2) pixel coordinates; pixel (i, j) has its center at (i + 0.5, j + 0.5)
    depth: np.ndarray  # (M,)
    conic: np.ndarray  # (M, 3) inverse 2D covariance (a, b, c) for a*dx^2 + 2b*dx*dy + c*dy^2
    radius: np.ndarray  # (M,) 3-sigma screen radius in pixels
    index: np.ndarray  # (M,) index into the source Gaussians


def project(gaussians: Gaussians, camera, width: int, height: int) -> Projected:
    """EWA splatting: perspective-project means and covariances to screen space."""
    right, up, forward = camera.basis()
    view = np.stack([right, up, forward])
    cam = (gaussians.means - np.asarray(camera.position, dtype=np.float64)) @ view.T
    keep = np.nonzero(cam[:, 2] > NEAR)[0]
    x, y, z = cam[keep].T
    focal = (height / 2.0) / np.tan(np.radians(camera.fov_deg) / 2.0)
    xy = np.stack([width / 2.0 + focal * x / z, height / 2.0 - focal * y / z], axis=-1)

    tan_y = np.tan(np.radians(camera.fov_deg) / 2.0)
    lim_x, lim_y = FRUSTUM_CLAMP * tan_y * width / height, FRUSTUM_CLAMP * tan_y
    xz = np.clip(x / z, -lim_x, lim_x)
    yz = np.clip(y / z, -lim_y, lim_y)
    jac = np.zeros((len(keep), 2, 3))
    jac[:, 0, 0] = focal / z
    jac[:, 0, 2] = -focal * xz / z
    jac[:, 1, 1] = -focal / z
    jac[:, 1, 2] = focal * yz / z
    t = jac @ view
    cov2d = t @ gaussians.covariances()[keep] @ np.transpose(t, (0, 2, 1))
    a = cov2d[:, 0, 0] + LOW_PASS
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + LOW_PASS
    det = a * c - b * b
    mid = 0.5 * (a + c)
    lambda_max = mid + np.sqrt(np.maximum(mid * mid - det, 0.0))
    radius = np.ceil(3.0 * np.sqrt(lambda_max))
    conic = np.stack([c / det, -b / det, a / det], axis=-1)
    return Projected(xy=xy, depth=z, conic=conic, radius=radius, index=keep)


def rasterize(proj: Projected, colors, opacities, width: int, height: int, background) -> np.ndarray:
    """Tile-based front-to-back alpha compositing; returns linear RGB (height, width, 3)."""
    tiles_x, tiles_y = -(-width // TILE), -(-height // TILE)
    x, y, r = proj.xy[:, 0], proj.xy[:, 1], proj.radius
    on_screen = (x + r > 0) & (x - r < width) & (y + r > 0) & (y - r < height)
    g = np.nonzero(on_screen)[0]
    x0 = np.clip(np.floor((x[g] - r[g]) / TILE), 0, tiles_x - 1).astype(int)
    x1 = np.clip(np.floor((x[g] + r[g]) / TILE), 0, tiles_x - 1).astype(int)
    y0 = np.clip(np.floor((y[g] - r[g]) / TILE), 0, tiles_y - 1).astype(int)
    y1 = np.clip(np.floor((y[g] + r[g]) / TILE), 0, tiles_y - 1).astype(int)
    span_x = x1 - x0 + 1
    counts = span_x * (y1 - y0 + 1)

    # Duplicate each Gaussian once per tile it touches, then sort by (tile, depth).
    pair_g = np.repeat(g, counts)
    k = np.arange(len(pair_g)) - np.repeat(np.cumsum(counts) - counts, counts)
    span = np.repeat(span_x, counts)
    pair_tile = (np.repeat(y0, counts) + k // span) * tiles_x + np.repeat(x0, counts) + k % span
    order = np.lexsort((proj.depth[pair_g], pair_tile))
    pair_g, pair_tile = pair_g[order], pair_tile[order]
    bounds = np.searchsorted(pair_tile, np.arange(tiles_x * tiles_y + 1))

    colors = np.asarray(colors, dtype=np.float64)[proj.index]
    opacities = np.asarray(opacities, dtype=np.float64)[proj.index]
    background = np.asarray(background, dtype=np.float64)
    image = np.empty((height, width, 3))
    for tile in range(tiles_x * tiles_y):
        ty, tx = divmod(tile, tiles_x)
        px0, py0 = tx * TILE, ty * TILE
        px1, py1 = min(px0 + TILE, width), min(py0 + TILE, height)
        ids = pair_g[bounds[tile]:bounds[tile + 1]]
        if len(ids) == 0:
            image[py0:py1, px0:px1] = background
            continue
        pxs, pys = np.meshgrid(np.arange(px0, px1) + 0.5, np.arange(py0, py1) + 0.5)
        pxs, pys = pxs.ravel()[None, :], pys.ravel()[None, :]
        pixel = np.zeros((pxs.shape[1], 3))
        transmittance = np.ones(pxs.shape[1])
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            dx = pxs - x[chunk, None]
            dy = pys - y[chunk, None]
            ca, cb, cc = proj.conic[chunk].T
            power = -0.5 * (ca[:, None] * dx * dx + cc[:, None] * dy * dy) - cb[:, None] * dx * dy
            alpha = np.minimum(ALPHA_MAX, opacities[chunk, None] * np.exp(power))
            alpha[alpha < ALPHA_MIN] = 0.0
            # Exclusive cumulative transmittance in front of each Gaussian, per pixel.
            through = np.cumprod(1.0 - alpha, axis=0)
            before = transmittance * np.vstack([np.ones((1, alpha.shape[1])), through[:-1]])
            pixel += (alpha * before).T @ colors[chunk]
            transmittance = transmittance * through[-1]
            if transmittance.max() < T_MIN:
                break
        pixel += transmittance[:, None] * background
        image[py0:py1, px0:px1] = pixel.reshape(py1 - py0, px1 - px0, 3)
    return image


def render_gaussians(gaussians: Gaussians, camera, width: int, height: int, background) -> np.ndarray:
    proj = project(gaussians, camera, width, height)
    return to_uint8(rasterize(proj, gaussians.colors, gaussians.opacities, width, height, background))


def render(scene: Scene, width: int = 400, height: int = 300, spacing: float = 0.03) -> np.ndarray:
    """Bake the scene into Gaussians and splat them to an (height, width, 3) uint8 image."""
    return render_gaussians(bake(scene, spacing), scene.camera, width, height, scene.background)
