# vvox

`vvox` turns triangle meshes into filled 3D masks for image analysis or
simulation. Load an STL, OBJ, or 3MF file, or pass a
`trimesh.Trimesh` or your own vertex and face arrays directly from Python.

## Why use vvox?

- **Repair common mesh defects before voxelizing.** Built-in cleanup merges
  duplicate vertices, removes duplicate or degenerate triangles, and can
  close small holes and correct inconsistent face winding. The optional
  MeshFix pass can help with larger gaps. [See what changed in the repair report](https://github.com/alvinccli/vvox/blob/v0.4.0/README.md#inspect-a-mesh-repair)
- **Match your simulation or image grid.** Supply the shape, origin, and voxel
  size to align the mask with an existing grid of cubic voxels, or let `vvox`
  fit the grid to the mesh. Use `prepare_mesh` once to reuse the same geometry
  at several resolutions.
- **Voxelize hollow parts and overlapping solids.** An inward-facing inner
  shell defines a cavity, and overlapping outward-facing shells stay filled.
  Both backends count voxel centers on the surface as occupied and check
  ambiguous crossings in float64, then with exact arithmetic if needed.
- **Keep large masks compact.** For the 514³ gyroid below, the packed dense
  mask stores one bit for every voxel (1 for occupied, 0 for empty) and uses
  16.97 MB. The sparse mask skips entirely empty 8 × 8 × 8 blocks and uses
  8.96 MB. The same mask in a NumPy `uint8` array uses one byte per voxel,
  or 135.8 MB.
- **Accelerate the same Python code with CUDA.** On the 514³ gyroid, a
  GTX 1070 Ti was 2.7× as fast as a Ryzen 5 1600X (median of five warm
  calls). Both returned byte-identical dense and sparse outputs.

[Install vvox](https://github.com/alvinccli/vvox/blob/v0.4.0/README.md#installation) · [Try the Python example](https://github.com/alvinccli/vvox/blob/v0.4.0/README.md#python-quick-start) · [Use the command line](https://github.com/alvinccli/vvox/blob/v0.4.0/README.md#command-line)

## Voxelizing a sheet gyroid

A thin wall winds through this cube, separating two networks of channels.
The 3D view and middle slice show the occupied voxels at pitch 1/64.
The benchmark uses the same 241,824-triangle mesh at each resolution.

![Voxelized sheet gyroid with openings on the cube faces, beside an XY slice showing the thin curved walls between the channels.](https://raw.githubusercontent.com/alvinccli/vvox/v0.4.0/benchmarks/gyroid-preview.png)

| Pitch | Padded grid | Grid cells | CPU median | CUDA median |
|---|---:|---:|---:|---:|
| 1/64 | 130³ | 2,197,000 | 8.91 s | 4.04 s |
| 1/128 | 258³ | 17,173,512 | 7.97 s | 2.19 s |
| 1/256 | 514³ | 135,796,744 | 13.28 s | 4.97 s |

Going from 130³ to 258³ halves the voxel size. Each tile of 16 × 16 columns
covers a smaller area of the gyroid. Rays that need exact arithmetic check
fewer triangles on average, cutting the total exact checks from 39,738 to
20,117. Both backends do these checks on the CPU, so both benefit.
[Timing breakdown](https://github.com/alvinccli/vvox/blob/v0.4.0/benchmarks/RESULTS.md#gyroid-timing-breakdown)

The table reports medians of five warm calls on a Ryzen 5 1600X and a GeForce GTX
1070 Ti. Each call returned both packed dense and sparse occupancy to the
host. The finest grid has 61.8× as many cells as the coarsest. It took
1.49× as long on CPU and 1.23× as long on CUDA. The two backends matched
both output hashes at every pitch.
[First-call timings, output sizes, and reproduction commands](https://github.com/alvinccli/vvox/blob/v0.4.0/benchmarks/RESULTS.md#generated-sheet-gyroid)

To run the gyroid demo from a checkout, install the CPU backend and run

```console
python -m pip install ".[cpu]"
python benchmarks/benchmark_vvox.py --shape gyroid --extent 2 --pitch 0.015625 --prepared --backend cpu
```

The script generates the mesh locally. Use `--pitch 0.0078125` or
`--pitch 0.00390625` for the finer grids. With the CUDA backend installed,
use `--backend cuda` to run the same cases on an NVIDIA GPU.

## Installation

For CPU voxelization, install the Numba backend.

```console
python -m pip install "vvox[cpu]"
```

From a source checkout, use `python -m pip install ".[cpu]"` in the repository
root.

For an NVIDIA GPU on Windows or Linux with a CUDA 12-compatible driver, install
the CUDA backend on its own or alongside the CPU backend.

```console
python -m pip install "vvox[cuda]"      # CuPy CUDA backend
python -m pip install "vvox[cpu,cuda]"  # both backends, auto prefers CUDA
```

The base distribution can be imported on its own. Voxelization requires at
least one installed backend. With both installed, `backend="auto"` prefers
an available CUDA device. Set `backend="cpu"` or `backend="cuda"` to choose
explicitly.

If open or nonmanifold edges remain after standard cleanup, the optional
`repair` extra lets `vvox` try MeshFix. In a test with a cylinder missing
its top cap, MeshFix closed all 12 remaining boundary edges. To install
it alongside the CPU backend, run

```console
python -m pip install "vvox[cpu,repair]"
```

See the [MeshFix licensing and research citation terms](https://github.com/pyvista/pymeshfix/blob/main/README.rst#algorithm-and-citation-policy).

## Python quick start

Voxelize a unit cube with four voxels along each edge.

```python
import trimesh

from vvox import voxelize_mesh

result = voxelize_mesh(
    trimesh.creation.box(),
    pitch=0.25,
    outputs=("dense", "sparse"),
    backend="auto",
)

occupancy_xyz = result.to_numpy()
print(int(occupancy_xyz.sum()))  # 64 occupied voxels
print(result.diagnostics.backend)
```

To use your own part, replace `trimesh.creation.box()` with a path such as
`"part.3mf"` and set `pitch` in the mesh's length units. The result stays in
memory. Inspect `result.repair_report` for mesh cleanup and repairs, or
`result.diagnostics` for the backend, semantics version, and counts of columns
that needed extra precision. Call `vvox.io.write_result(...)` to save it.

### Inspect a mesh repair

Removing one triangle from a box leaves three exposed edges. Built-in
cleanup closes this hole, and the report lets you check that the surface
is watertight before voxelization.

```python
import trimesh
from vvox import prepare_mesh

box = trimesh.creation.box()
box.faces = box.faces[1:]  # Remove one triangle.
prepared = prepare_mesh(box)
report = prepared.repair_report
print(report.initial.boundary_edge_count, report.final.boundary_edge_count)  # 3 0
print(report.final.watertight)  # True
```

Pass `prepared` to `voxelize_mesh` to reuse the repaired surface. If the
final surface is still open or has inconsistent face winding, `prepare_mesh`
raises `InvalidMeshError` with the repair report attached.

### A hollow shape on a fixed grid

Generate a torus and voxelize it on a caller-defined grid. Requesting sparse
output stores occupancy in active `8 × 8 × 8` bricks.

```python
import trimesh

from vvox import voxelize_mesh_on_grid

ring = trimesh.creation.torus(
    major_radius=0.875, minor_radius=0.125, major_sections=128, minor_sections=32
)
result = voxelize_mesh_on_grid(
    ring,
    shape_xyz=(128, 128, 128),
    origin_xyz=(-1, -1, -1),
    pitch=1 / 64,
    outputs=("sparse",),
)
occupancy = result.to_numpy()  # Expand the bricks to inspect individual voxels.
print(occupancy[64, 64, 64], occupancy[120, 64, 64])  # 0 in the hole, 1 in the tube
```

On CPU, sparse-only voxelization builds the bricks directly from the occupied
intervals. On this grid the ring occupies 272 of 4,096 bricks. The sparse
arrays use 20,672 bytes, compared with 262,144 bytes for packed dense
occupancy. Supply the mesh and grid in the same coordinate frame and units.

In a separate benchmark at the same pitch, the 8,192-triangle torus took
279 ms on CPU and 13.5 ms on CUDA on an auto-fit 130 × 130 × 18 grid
(five warm calls on the Ryzen 5 1600X and GTX 1070 Ti).
[Torus preview and timings](https://github.com/alvinccli/vvox/blob/v0.4.0/benchmarks/RESULTS.md#generated-torus)

## Command line

To use the torus above as a CLI input, run `ring.export("ring.3mf")` in the
same Python session. Then run the voxelizer from that directory.

```console
vvox voxelize ring.3mf --pitch 0.015625 --backend auto --outputs dense,sparse --out-dir output
```

To reproduce the fixed-grid sparse result from the Python example, run

```console
vvox voxelize ring.3mf --pitch 0.015625 --shape-xyz 128 128 128 --origin-xyz -1 -1 -1 --outputs sparse --out-dir output-fixed
```

The CLI prints a repair summary and writes the full report under `mesh_repair`
in `metadata.json`. It also writes the requested `dense.npz` and/or
`sparse_bricks.npz` files.

## Documentation

- [Usage guide](https://github.com/alvinccli/vvox/blob/v0.4.0/docs/usage.md): inputs, grids, backends, outputs, CUDA setup,
  troubleshooting, and complete examples.
- [Design decisions](https://github.com/alvinccli/vvox/blob/v0.4.0/docs/design.md): architectural choices, tradeoffs, and
  their advantages.
- [Voxelization semantics](https://github.com/alvinccli/vvox/blob/v0.4.0/docs/voxelization-semantics.md): the formal occupancy and
  numerical-resolution contract.
- [Development guide](https://github.com/alvinccli/vvox/blob/v0.4.0/docs/development.md): environment setup, repository
  structure, testing, benchmarks, and release checks.
- [Benchmark snapshot](https://github.com/alvinccli/vvox/blob/v0.4.0/benchmarks/RESULTS.md): dated CPU/CUDA development
  measurements.
- [Changelog](https://github.com/alvinccli/vvox/blob/v0.4.0/CHANGELOG.md): versioned user-facing changes and compatibility
  notes.

## Development

The checked-in environment installs the project editable with both backends and
development tools:

```console
micromamba create -y -p ./.micromamba -f environment.yml
micromamba run -p ./.micromamba python -m pytest -q --basetemp .vvox-runtime/pytest-temp tests
```

See the [development guide](https://github.com/alvinccli/vvox/blob/v0.4.0/docs/development.md) for the complete workflow.

## License

`vvox` is distributed under the BSD 3-Clause License. See [LICENSE](https://github.com/alvinccli/vvox/blob/v0.4.0/LICENSE).
