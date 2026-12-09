"""Compare per-frame render time and image error of ray tracing vs Gaussian splatting."""

import argparse
import time

import numpy as np

import render
from src import gaussian_splatting as gs
from src import raytracer as rt
from src.png import write_png


def build_grid_scene(count: int) -> rt.Scene:
    """``count`` small spheres in a square grid on the default ground, light and camera."""
    base = render.build_scene()
    side = int(np.ceil(np.sqrt(count)))
    xs, zs = np.meshgrid(np.linspace(-3.0, 3.0, side), np.linspace(2.5, 9.0, side))
    radius = 1.8 / side
    colors = np.random.default_rng(0).uniform(0.2, 0.9, size=(count, 3))
    spheres = [
        rt.Sphere(center=(x, radius, z), radius=radius, color=tuple(c))
        for (x, z), c in zip(list(zip(xs.ravel(), zs.ravel()))[:count], colors)
    ]
    return rt.Scene(spheres + [base.objects[-1]], base.light, base.camera)


def best_time(fn, repeats: int):
    best, result = np.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return best, result


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def benchmark(name: str, scene: rt.Scene, width: int, height: int, repeats: int, image_dir=None):
    t_rt, ref = best_time(lambda: rt.render(scene, width, height), repeats)
    t_bake, gaussians = best_time(lambda: gs.bake(scene), 1)
    t_splat, img = best_time(
        lambda: gs.render_gaussians(gaussians, scene.camera, width, height, scene.background), repeats
    )
    if image_dir:
        write_png(f"{image_dir}/{name}_raytrace.png", ref)
        write_png(f"{image_dir}/{name}_splat.png", img)
    return {
        "scene": name,
        "objects": len(scene.objects),
        "gaussians": len(gaussians),
        "raytrace_s": t_rt,
        "bake_s": t_bake,
        "splat_s": t_splat,
        "speedup": t_rt / t_splat,
        "psnr_db": psnr(ref, img),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--grid", type=int, nargs="*", default=[16, 64, 256], help="sphere counts")
    parser.add_argument("--image-dir", help="also write <scene>_raytrace.png / <scene>_splat.png here")
    args = parser.parse_args(argv)

    scenes = [(name, build()) for name, build in render.SCENES.items()]
    scenes += [(f"grid{n}", build_grid_scene(n)) for n in args.grid]
    print(f"{args.width}x{args.height}, best of {args.repeats}\n")
    print("| scene | objects | gaussians | ray trace (s) | splat bake (s) | splat frame (s) | speedup | PSNR (dB) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, scene in scenes:
        r = benchmark(name, scene, args.width, args.height, args.repeats, args.image_dir)
        print(
            f"| {r['scene']} | {r['objects']} | {r['gaussians']} | {r['raytrace_s']:.3f} | "
            f"{r['bake_s']:.3f} | {r['splat_s']:.3f} | {r['speedup']:.2f}x | {r['psnr_db']:.1f} |"
        )


if __name__ == "__main__":
    main()
