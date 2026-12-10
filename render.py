"""Render a demo scene (two spheres, or a cube) to a PNG with ray tracing or Gaussian splatting."""

import argparse

from src import gaussian_splatting
from src.png import write_png
from src.raytracer import Box, Camera, Plane, PointLight, Scene, Sphere, render

RED = (0.9, 0.15, 0.15)
BLUE = (0.15, 0.3, 0.9)
GROUND = (0.8, 0.8, 0.8)
GREEN = (0.2, 0.75, 0.3)


def build_scene() -> Scene:
    return Scene(
        objects=[
            Sphere(center=(-0.9, 0.8, 4.0), radius=0.8, color=RED),
            Sphere(center=(1.0, 0.6, 3.2), radius=0.6, color=BLUE),
            Plane(point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), color=GROUND),
        ],
        light=PointLight(position=(-4.0, 6.0, 1.0)),
        camera=Camera(position=(0.0, 1.4, -1.0), look_at=(0.0, 0.6, 3.5), fov_deg=60.0),
    )


def build_cube_scene() -> Scene:
    return Scene(
        objects=[
            Box(center=(0.0, 0.6, 3.5), size=(1.2, 1.2, 1.2), color=GREEN, yaw_deg=30.0),
            Plane(point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), color=GROUND),
        ],
        light=PointLight(position=(-4.0, 6.0, 1.0)),
        camera=Camera(position=(0.0, 1.8, -0.5), look_at=(0.0, 0.5, 3.5), fov_deg=60.0),
    )


SCENES = {"spheres": build_scene, "cube": build_cube_scene}
RENDERERS = {"raytrace": render, "splat": gaussian_splatting.render}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=sorted(SCENES), default="spheres")
    parser.add_argument("--renderer", choices=sorted(RENDERERS), default="raytrace")
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=300)
    args = parser.parse_args(argv)
    write_png(args.output, RENDERERS[args.renderer](SCENES[args.scene](), args.width, args.height))
    print(f"Wrote {args.output} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
