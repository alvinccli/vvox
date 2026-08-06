# vvox

`vvox` is a binary mesh voxelizer with interchangeable CPU and NVIDIA CUDA
backends. It accepts STL, OBJ, and 3MF triangle meshes and produces packed dense
occupancy, sparse `8x8x8` bricks, or both.

The CPU and CUDA implementations follow the same versioned geometric contract.
Numerically ambiguous columns are resolved through progressively stronger
float32, float64, and exact-arithmetic stages instead of being accepted with an
arbitrary tolerance.

## Features

- Automatic CUDA-to-CPU backend selection, with explicit `cpu` and `cuda`
  modes when execution must be controlled.
- Defined signed-winding and surface-boundary behavior across both backends.
- Auto-derived grids and exact caller-supplied Cartesian grids.
- File paths, `trimesh.Trimesh`, raw vertex/face arrays, and reusable prepared
  meshes as inputs.
- Built-in 3MF dependencies and structured mesh-cleanup and repair reports.
- Packed dense output and sparse bricks without requiring dense materialization
  for sparse-only CPU jobs.
- Diagnostics identifying the backend, semantics version, and robust-resolution
  work performed.

## Installation

Install at least one execution backend:

```console
python -m pip install "vvox[cpu]"       # Numba CPU backend
python -m pip install "vvox[cuda]"      # CuPy CUDA backend
python -m pip install "vvox[cpu,cuda]"  # both; auto prefers CUDA
```

The CUDA extra targets CUDA 12 on Windows and Linux and requires a compatible
NVIDIA driver. The base distribution can be imported without CuPy or Numba, but
voxelization requires an installed backend.

For optional best-effort repair of difficult non-watertight meshes:

```console
python -m pip install "vvox[cpu,repair]"
```

## Python quick start

```python
from vvox import voxelize_mesh

result = voxelize_mesh(
    "input.3mf",
    pitch=0.05,
    outputs=("dense", "sparse"),
    backend="auto",
)

occupancy_xyz = result.to_numpy()
print(result.metadata.shape_xyz)
print(result.diagnostics.backend)
```

The Python API keeps results in memory. It does not write output files unless
`vvox.io.write_result(...)` is called explicitly.

When another application owns the grid, use the fixed-grid API:

```python
from vvox import voxelize_mesh_on_grid

result = voxelize_mesh_on_grid(
    "input.stl",
    shape_xyz=(50, 50, 50),
    origin_xyz=(-2.5, -2.5, -2.5),
    pitch=0.1,
    outputs=("dense",),
    backend="cpu",
)
occupancy_xyz = result.to_numpy(order="xyz")
```

Mesh coordinates, grid origin, and pitch must use the same units. `vvox` does
not apply application-level unit conversions or affine transforms.

## Command line

```console
vvox voxelize input.3mf --pitch 0.05 --backend auto --outputs dense,sparse --out-dir output
```

For a fixed grid:

```console
vvox voxelize input.stl --pitch 0.1 --backend cpu --shape-xyz 50 50 50 --origin-xyz -2.5 -2.5 -2.5 --outputs dense --out-dir output
```

The CLI writes `metadata.json` and the requested `dense.npz` and/or
`sparse_bricks.npz` files.

## Documentation

- [Usage guide](docs/usage.md): inputs, grids, backends, outputs, CUDA setup,
  troubleshooting, and complete examples.
- [Design decisions](docs/design.md): architectural choices, tradeoffs, and
  their advantages.
- [Voxelization semantics](docs/voxelization-semantics.md): the formal occupancy and
  numerical-resolution contract.
- [Development guide](docs/development.md): environment setup, repository
  structure, testing, benchmarks, and release checks.
- [Benchmark snapshot](benchmarks/RESULTS.md): dated CPU/CUDA development
  measurements.
- [Changelog](CHANGELOG.md): versioned user-facing changes and compatibility
  notes.

## Development

The checked-in environment installs the project editable with both backends and
development tools:

```console
micromamba create -y -p ./.micromamba -f environment.yml
micromamba run -p ./.micromamba python -m pytest -q --basetemp .vvox-runtime/pytest-temp tests
```

See the [development guide](docs/development.md) for the complete workflow.

## License

`vvox` is distributed under the BSD 3-Clause License. See [LICENSE](LICENSE).
