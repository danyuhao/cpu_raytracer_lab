"""Render the default scene to output.png."""

import argparse

from src.png import write_png
from src.raytracer import Camera, Plane, PointLight, Scene, Sphere, render

RED = (0.9, 0.15, 0.15)
BLUE = (0.15, 0.3, 0.9)
GROUND = (0.8, 0.8, 0.8)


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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=300)
    args = parser.parse_args(argv)
    write_png(args.output, render(build_scene(), args.width, args.height))
    print(f"Wrote {args.output} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
