# CPU Ray Tracer Lab

Minimal CPU ray tracer in pure Python + NumPy: ray/sphere and ray/plane intersection,
Lambert shading and hard shadows from a single point light. PNGs are written with the
standard library (`zlib` + `struct`), so NumPy is the only runtime dependency.

![output](output.png)

## Quick Start
```bash
pip install -r requirements.txt
python render.py            # writes output.png (400x300)
pytest -v
```

## Project Structure
- `src/raytracer.py`: intersection math, scene types (`Sphere`, `Plane`, `PointLight`, `Camera`, `Scene`), `trace` and `render`.
- `src/png.py`: dependency-free PNG encoder.
- `render.py`: default scene (red + blue sphere on a ground plane) and CLI.
- `tests/`: intersection math, shadow rays, PNG encoding and render checks.
