"""独立的 NumPy 高斯投影与深度合成实验。

三个阶段：
1. 圆形斑点：只投影高斯中心，按深度给一个各向同性的屏幕半径。
2. 椭圆投影（EWA）：Σ' = J W Σ Wᵀ Jᵀ，把 3D 协方差投影成 2D 椭圆。
3. 深度合成：按中心深度从前到后排序做 alpha 混合，换到另一侧相机后顺序反转。

另外演示中心深度排序的局限：两个相交的细长高斯，按中心排序全图只有一个前后顺序，
按像素排序则左右两半前后不同。

只依赖 NumPy 和标准库，不使用 ``src/`` 下的光线追踪代码。
运行 ``python gaussian_depth.py`` 生成对照图并执行断言。
"""

import argparse
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 240, 180
FOV_DEG = 40.0
ALPHA_MAX = 0.99
BACKGROUND = np.array([0.08, 0.08, 0.08])
RED = (0.9, 0.15, 0.15)
BLUE = (0.15, 0.3, 0.9)
GUTTER = 4
DEFAULT_OUTPUT = Path(__file__).with_name("gaussian_depth_compare.png")


def normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotation(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues 旋转矩阵。"""
    k = normalize(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    a = np.radians(angle_deg)
    return np.eye(3) + np.sin(a) * kx + (1.0 - np.cos(a)) * kx @ kx


def frame_from_axis(axis) -> np.ndarray:
    """第一列为 ``axis`` 的正交旋转矩阵。"""
    x = normalize(axis)
    helper = np.array([0.0, 1.0, 0.0]) if abs(x[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    z = normalize(np.cross(x, helper))
    return np.stack([x, np.cross(z, x), z], axis=-1)


@dataclass
class Gaussians:
    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3)，沿旋转矩阵各列的标准差
    rotations: np.ndarray  # (N, 3, 3)
    colors: np.ndarray  # (N, 3) 线性 RGB
    opacities: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.means)

    def covariances(self) -> np.ndarray:
        """Σ = R S Sᵀ Rᵀ。"""
        m = self.rotations * self.scales[:, None, :]
        return m @ np.transpose(m, (0, 2, 1))


def make_gaussians(means, scales, rotations, colors, opacity=0.85) -> Gaussians:
    means = np.asarray(means, dtype=np.float64)
    return Gaussians(
        means=means,
        scales=np.asarray(scales, dtype=np.float64),
        rotations=np.asarray(rotations, dtype=np.float64),
        colors=np.asarray(colors, dtype=np.float64),
        opacities=np.full(len(means), float(opacity)),
    )


@dataclass
class Camera:
    position: tuple
    look_at: tuple = (0.0, 0.0, 0.0)
    up: tuple = (0.0, 1.0, 0.0)
    fov_deg: float = FOV_DEG
    width: int = WIDTH
    height: int = HEIGHT

    def basis(self) -> np.ndarray:
        """行向量为 (right, up, forward) 的世界到相机旋转 W。"""
        forward = normalize(np.subtract(self.look_at, self.position))
        right = np.cross(self.up, forward)
        if np.linalg.norm(right) < 1e-9:
            raise ValueError("up 不能与视线方向平行")
        right = normalize(right)
        return np.stack([right, np.cross(forward, right), forward])

    @property
    def focal(self) -> float:
        """像素单位焦距。"""
        return (self.height / 2.0) / np.tan(np.radians(self.fov_deg) / 2.0)

    def to_camera(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=np.float64) - np.asarray(self.position, dtype=np.float64)) @ self.basis().T

    def to_screen(self, cam) -> np.ndarray:
        """相机坐标 -> 像素坐标；像素 (i, j) 的中心在 (i + 0.5, j + 0.5)。"""
        x, y, z = np.moveaxis(cam, -1, 0)
        f = self.focal
        return np.stack([self.width / 2.0 + f * x / z, self.height / 2.0 - f * y / z], axis=-1)

    def pixel_grid(self):
        u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        return u, v

    def pixel_rays(self) -> np.ndarray:
        """每个像素中心的单位世界方向，(H, W, 3)。"""
        u, v = self.pixel_grid()
        f = self.focal
        local = np.stack([(u - self.width / 2.0) / f, (self.height / 2.0 - v) / f, np.ones_like(u)], axis=-1)
        return normalize(local @ self.basis())


@dataclass
class Splats:
    xy: np.ndarray  # (N, 2) 像素坐标
    depth: np.ndarray  # (N,) 中心在相机坐标系下的 z
    cov2d: np.ndarray  # (N, 2, 2) 屏幕协方差（像素²）


def projection_jacobian(cam: np.ndarray, focal: float) -> np.ndarray:
    """透视投影 (x, y, z) -> (f x / z, -f y / z) 在高斯中心处的雅可比，(N, 2, 3)。"""
    x, y, z = cam.T
    jac = np.zeros((len(cam), 2, 3))
    jac[:, 0, 0] = focal / z
    jac[:, 0, 2] = -focal * x / z**2
    jac[:, 1, 1] = -focal / z
    jac[:, 1, 2] = focal * y / z**2
    return jac


def project_ewa(g: Gaussians, camera: Camera) -> Splats:
    """椭圆投影：Σ' = J W Σ Wᵀ Jᵀ。"""
    cam = camera.to_camera(g.means)
    if np.any(cam[:, 2] <= 0.0):
        raise ValueError("高斯中心必须位于相机前方")
    t = projection_jacobian(cam, camera.focal) @ camera.basis()
    cov2d = t @ g.covariances() @ np.transpose(t, (0, 2, 1))
    return Splats(xy=camera.to_screen(cam), depth=cam[:, 2], cov2d=cov2d)


def project_circles(g: Gaussians, camera: Camera) -> Splats:
    """圆形斑点：屏幕半径 = f · 平均尺度 / z，忽略协方差的方向。"""
    cam = camera.to_camera(g.means)
    if np.any(cam[:, 2] <= 0.0):
        raise ValueError("高斯中心必须位于相机前方")
    sigma = camera.focal * g.scales.mean(axis=1) / cam[:, 2]
    cov2d = sigma[:, None, None] ** 2 * np.eye(2)
    return Splats(xy=camera.to_screen(cam), depth=cam[:, 2], cov2d=cov2d)


def splat_alphas(splats: Splats, opacities, camera: Camera) -> np.ndarray:
    """每个高斯在每个像素上的 alpha，(N, H, W)。"""
    u, v = camera.pixel_grid()
    conic = np.linalg.inv(splats.cov2d)
    dx = u[None] - splats.xy[:, 0, None, None]
    dy = v[None] - splats.xy[:, 1, None, None]
    power = -0.5 * (
        conic[:, 0, 0, None, None] * dx * dx
        + 2.0 * conic[:, 0, 1, None, None] * dx * dy
        + conic[:, 1, 1, None, None] * dy * dy
    )
    return np.minimum(ALPHA_MAX, np.asarray(opacities)[:, None, None] * np.exp(power))


def composite(alphas, colors, order, background=BACKGROUND) -> np.ndarray:
    """前到后 alpha 混合：C = Σ cᵢ αᵢ Πⱼ<ᵢ (1 - αⱼ) + T_N · 背景。

    ``order`` 为 (N,) 时全图共用一个顺序（中心深度排序），为 (N, H, W) 时每个像素各自排序。
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.float64)
    order = np.asarray(order)
    if order.ndim == 1:
        order = np.broadcast_to(order[:, None, None], alphas.shape)
    a = np.take_along_axis(alphas, order, axis=0)
    c = colors[order]  # (N, H, W, 3)
    image = np.zeros(alphas.shape[1:] + (3,))
    transmittance = np.ones(alphas.shape[1:])
    for i in range(len(a)):
        image += (transmittance * a[i])[..., None] * c[i]
        transmittance = transmittance * (1.0 - a[i])
    return image + transmittance[..., None] * np.asarray(background, dtype=np.float64)


def center_depth_order(splats: Splats) -> np.ndarray:
    """按中心深度从近到远排序。"""
    return np.argsort(splats.depth, kind="stable")


def ray_peak_depth(g: Gaussians, camera: Camera) -> np.ndarray:
    """沿每条像素光线高斯密度最大处的深度 t* = dᵀΣ⁻¹(μ-o) / dᵀΣ⁻¹d，(N, H, W)。"""
    d = camera.pixel_rays()
    inv = np.linalg.inv(g.covariances())
    rel = g.means - np.asarray(camera.position, dtype=np.float64)
    num = np.einsum("hwi,nij,nj->nhw", d, inv, rel)
    den = np.einsum("hwi,nij,hwj->nhw", d, inv, d)
    return num / den


def per_pixel_order(g: Gaussians, camera: Camera) -> np.ndarray:
    return np.argsort(ray_peak_depth(g, camera), axis=0, kind="stable")


def render(g: Gaussians, camera: Camera, shape="ellipse", order="center") -> np.ndarray:
    """返回 (H, W, 3) 线性 RGB。``order`` 可为 'center'、'reversed' 或 'pixel'。"""
    splats = project_ewa(g, camera) if shape == "ellipse" else project_circles(g, camera)
    alphas = splat_alphas(splats, g.opacities, camera)
    if order == "center":
        idx = center_depth_order(splats)
    elif order == "reversed":
        idx = center_depth_order(splats)[::-1]
    elif order == "pixel":
        idx = per_pixel_order(g, camera)
    else:
        raise ValueError(f"未知排序方式: {order}")
    return composite(alphas, g.colors, idx)


# ---------- 场景 ----------

VIEW_A = Camera(position=(0.0, 0.0, -5.0))
VIEW_B = Camera(position=(0.0, 0.0, 5.0))  # 绕原点转到另一侧（180°）


def overlap_scene() -> Gaussians:
    """红高斯靠 -z、蓝高斯靠 +z，两者在屏幕上大面积重叠。"""
    return make_gaussians(
        means=[(-0.3, 0.05, -0.6), (0.3, -0.05, 0.6)],
        scales=[(0.9, 0.3, 0.3), (0.3, 0.9, 0.3)],
        rotations=[rotation((0.3, 0.4, 1.0), 35.0), rotation((1.0, -0.5, 0.4), -40.0)],
        colors=[RED, BLUE],
    )


def crossing_scene() -> Gaussians:
    """两根相交的细长高斯：红的左端近、蓝的右端近，蓝中心略远。"""
    return make_gaussians(
        means=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.1)],
        scales=[(1.4, 0.22, 0.05), (1.4, 0.22, 0.05)],
        rotations=[frame_from_axis((1.0, 0.0, 1.0)), frame_from_axis((1.0, 0.0, -1.0))],
        colors=[RED, BLUE],
    )


def overlap_mask(g: Gaussians, camera: Camera, threshold=0.3) -> np.ndarray:
    """两个高斯 alpha 都超过阈值的像素。"""
    alphas = splat_alphas(project_ewa(g, camera), g.opacities, camera)
    return np.all(alphas > threshold, axis=0)


def mean_color(image, mask) -> np.ndarray:
    return image[mask].mean(axis=0)


# ---------- 输出 ----------


def to_uint8(image) -> np.ndarray:
    return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def encode_png(image: np.ndarray) -> bytes:
    """把 (H, W, 3) uint8 编码为 PNG（zlib + struct）。"""
    image = np.ascontiguousarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image 必须是 (H, W, 3) uint8")
    h, w, _ = image.shape
    raw = np.zeros((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = image.reshape(h, w * 3)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


def tile(panels, columns: int) -> np.ndarray:
    h, w, _ = panels[0].shape
    rows = -(-len(panels) // columns)
    sheet = np.full((rows * h + (rows + 1) * GUTTER, columns * w + (columns + 1) * GUTTER, 3), 1.0)
    for k, panel in enumerate(panels):
        r, c = divmod(k, columns)
        y, x = GUTTER + r * (h + GUTTER), GUTTER + c * (w + GUTTER)
        sheet[y:y + h, x:x + w] = panel
    return sheet


def comparison_panels() -> list:
    """上排：圆斑(A) / 椭圆(A) / 椭圆(B)；下排：反序合成(A) / 相交-中心排序 / 相交-逐像素排序。"""
    g, x = overlap_scene(), crossing_scene()
    return [
        render(g, VIEW_A, shape="circle"),
        render(g, VIEW_A),
        render(g, VIEW_B),
        render(g, VIEW_A, order="reversed"),
        render(x, VIEW_A, order="center"),
        render(x, VIEW_A, order="pixel"),
    ]


def check() -> dict:
    """可执行断言；返回关键数值供打印。"""
    g = overlap_scene()

    # 1. 圆斑各向同性；EWA 投影得到非各向同性的椭圆。
    circle = project_circles(g, VIEW_A).cov2d
    assert np.allclose(circle[:, 0, 1], 0.0) and np.allclose(circle[:, 0, 0], circle[:, 1, 1])
    ellipse = project_ewa(g, VIEW_A).cov2d
    eig = np.linalg.eigvalsh(ellipse)
    axis_ratio = np.sqrt(eig[:, 1] / eig[:, 0])
    assert np.all(axis_ratio > 1.5), axis_ratio

    # 2. 相机转到另一侧，中心深度顺序反转。
    order_a = center_depth_order(project_ewa(g, VIEW_A))
    order_b = center_depth_order(project_ewa(g, VIEW_B))
    assert order_a.tolist() == [0, 1] and order_b.tolist() == [1, 0], (order_a, order_b)

    # 3. 重叠区：A 中偏红，B 中偏蓝；A 若按反序合成则偏蓝。
    mask_a, mask_b = overlap_mask(g, VIEW_A), overlap_mask(g, VIEW_B)
    assert mask_a.sum() > 100 and mask_b.sum() > 100
    color_a = mean_color(render(g, VIEW_A), mask_a)
    color_b = mean_color(render(g, VIEW_B), mask_b)
    color_a_rev = mean_color(render(g, VIEW_A, order="reversed"), mask_a)
    assert color_a[0] > color_a[2] + 0.2, color_a
    assert color_b[2] > color_b[0] + 0.2, color_b
    assert color_a_rev[2] > color_a_rev[0] + 0.2, color_a_rev

    # 4. 中心排序的局限：右半边蓝其实更近，但中心排序仍让红盖住蓝。
    x = crossing_scene()
    peak = ray_peak_depth(x, VIEW_A)
    mask_x = overlap_mask(x, VIEW_A)
    right = mask_x & (VIEW_A.pixel_grid()[0] > WIDTH / 2 + 10)
    assert right.sum() > 50
    assert np.all(peak[1][right] < peak[0][right])
    center_right = mean_color(render(x, VIEW_A, order="center"), right)
    pixel_right = mean_color(render(x, VIEW_A, order="pixel"), right)
    assert center_right[0] > center_right[2] + 0.2, center_right
    assert pixel_right[2] > pixel_right[0] + 0.2, pixel_right

    return {
        "ellipse_axis_ratio": axis_ratio,
        "order_a": order_a,
        "order_b": order_b,
        "overlap_rgb_a": color_a,
        "overlap_rgb_b": color_b,
        "overlap_rgb_a_reversed": color_a_rev,
        "crossing_right_rgb_center_sort": center_right,
        "crossing_right_rgb_pixel_sort": pixel_right,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="高斯投影与深度合成实验")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    results = check()
    for key, value in results.items():
        print(f"{key}: {np.round(value, 3)}")
    Path(args.output).write_bytes(encode_png(to_uint8(tile(comparison_panels(), columns=3))))
    print(f"断言全部通过，已写出 {args.output}")


if __name__ == "__main__":
    main()
