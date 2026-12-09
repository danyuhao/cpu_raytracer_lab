# CPU Ray Tracer Lab

Minimal CPU ray tracer in pure Python + NumPy: ray/sphere, ray/plane and ray/box intersection,
Lambert shading and hard shadows from a single point light. PNGs are written with the
standard library (`zlib` + `struct`), so NumPy is the only runtime dependency.

![output](output.png) ![cube](cube.png)

## Quick Start
```bash
pip install -r requirements.txt
python render.py            # writes output.png (400x300)
python render.py --scene cube --output cube.png
pytest -v
```

## Project Structure
- `src/raytracer.py`: intersection math, scene types (`Sphere`, `Plane`, `Box`, `PointLight`, `Camera`, `Scene`), `trace` and `render`.
- `src/png.py`: dependency-free PNG encoder.
- `render.py`: demo scenes (`spheres`: red + blue sphere; `cube`: rotated green cube; both on a ground plane) and CLI.
- `tests/`: intersection math, shadow rays, PNG encoding and render checks.
