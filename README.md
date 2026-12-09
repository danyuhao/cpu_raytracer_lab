# CPU Ray Tracer Lab

Minimal CPU ray tracer in pure Python + NumPy: ray/sphere, ray/plane and ray/box intersection,
Lambert shading and hard shadows from a single point light. A second renderer draws the same
scenes with 3D Gaussian Splatting. PNGs are written with the
standard library (`zlib` + `struct`), so NumPy is the only runtime dependency.

| | spheres | cube |
|---|---|---|
| ray trace | ![output](output.png) | ![cube](cube.png) |
| Gaussian splatting | ![output_splat](output_splat.png) | ![cube_splat](cube_splat.png) |

## Quick Start
```bash
pip install -r requirements.txt
python render.py            # writes output.png (400x300)
python render.py --scene cube --output cube.png
python render.py --renderer splat --output output_splat.png
python benchmark.py         # ray trace vs splatting timing + PSNR
pytest -v
```

## Project Structure
- `src/raytracer.py`: intersection math, scene types (`Sphere`, `Plane`, `Box`, `PointLight`, `Camera`, `Scene`), `trace` and `render`.
- `src/gaussian_splatting.py`: bakes scene surfaces into flat 3D Gaussians (colors lit by the ray tracer's `shade`), then EWA projection, 16x16 tile binning, per-tile depth sort and front-to-back alpha compositing.
- `benchmark.py`: per-frame timing and PSNR of both renderers, including grids of 16/64/256 spheres.
- `src/png.py`: dependency-free PNG encoder.
- `render.py`: demo scenes (`spheres`: red + blue sphere; `cube`: rotated green cube; both on a ground plane) and CLI.
- `tests/`: intersection math, shadow rays, PNG encoding and render checks.

## Gaussian Splatting vs Ray Tracing

`python benchmark.py` (400x300, best of 3, one CPU core; PSNR is the splat image against the ray-traced one):

| scene | objects | gaussians | ray trace (s) | splat bake (s) | splat frame (s) | speedup | PSNR (dB) |
|---|---|---|---|---|---|---|---|
| spheres | 3 | 106265 | 0.071 | 0.065 | 0.715 | 0.10x | 28.2 |
| cube | 2 | 101901 | 0.054 | 0.040 | 0.760 | 0.07x | 30.3 |
| grid16 | 17 | 137549 | 0.231 | 0.171 | 1.009 | 0.23x | 24.8 |
| grid64 | 65 | 137549 | 0.835 | 0.532 | 1.013 | 0.82x | 22.8 |
| grid256 | 257 | 137613 | 3.265 | 2.076 | 1.077 | 3.03x | 21.0 |

"splat frame" is the per-frame cost once the Gaussians are baked; baking runs once per scene/light.
Ray tracing cost grows with object count, while splatting cost depends on the number of Gaussians,
so splatting is slower for the 2-3 object demo scenes and faster from roughly 64+ objects. The
splatting loop is tiled for a GPU; in NumPy each tile is a Python iteration.
