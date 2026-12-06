# Using vvox

This guide covers installation, mesh preparation, grid conventions, backend
selection, result representations, persistence, and common operational issues.

## Installation profiles

`vvox` keeps execution backends optional so importing the package does not load
CuPy, initialize CUDA, or require Numba.

| Installation | Intended use |
|---|---|
| `python -m pip install "vvox[cpu]"` | Portable Numba CPU execution |
| `python -m pip install "vvox[cuda]"` | NVIDIA CUDA execution on Windows or Linux |
| `python -m pip install "vvox[cpu,cuda]"` | Both backends with automatic selection |
| `python -m pip install "vvox[cpu,repair]"` | CPU plus optional advanced mesh repair |

The base dependencies include NumPy, Trimesh, NetworkX, and lxml. NetworkX and
lxml are included because Trimesh needs them for 3MF input. `pymeshfix` is kept
in the optional `repair` extra because it brings a substantially larger repair
stack and is not needed for already valid meshes.

For an editable source installation:

```console
python -m pip install -e ".[cpu,cuda,dev]"
```

## Backend selection

Every voxelization call accepts `backend="auto"`, `"cpu"`, or `"cuda"`.

- `auto` probes the requested CUDA device and uses CUDA when it is available;
  otherwise it selects CPU.
- `cpu` requires the CPU extra and requires `device=0`.
- `cuda` requires the CUDA extra, a compatible NVIDIA driver, and a valid
  device index.

Automatic selection handles availability only. Once CUDA execution begins, a
compilation, memory, or kernel-execution failure is returned to the caller. It
is not hidden by rerunning the operation on CPU.

```python
from vvox import voxelize_mesh

cpu_result = voxelize_mesh("input.stl", pitch=0.1, backend="cpu")
cuda_result = voxelize_mesh("input.stl", pitch=0.1, backend="cuda", device=0)
```

## Supported inputs

Both grid APIs accept:

- a path to an STL, OBJ, or 3MF triangle mesh;
- a `trimesh.Trimesh` object;
- `MeshArrays(vertices=..., faces=...)`; or
- a reusable `PreparedMesh` returned by `prepare_mesh`.

`MeshArrays.vertices` must be a finite `(V, 3)` numeric array.
`MeshArrays.faces` must be an `(F, 3)` integer array with valid vertex indices.
`trimesh.Scene` is not accepted; combine its geometry into one triangle mesh
before passing it to `vvox`.

Direct inputs are copied before cleanup, so caller-owned meshes and arrays are
not modified.

## Mesh preparation and reuse

Preparation normalizes imported geometry, removes safe topology defects, checks
watertightness and winding, and optionally attempts advanced repair. Its
structured report records what was observed and changed.

Vertex welding uses a rounding grid anchored at the mesh minimum, with spacing
of `1e-8` times the largest axis extent. The first vertex in each cell supplies
the coordinates. Same-facing duplicate triangles reduce to one copy.
Opposite-facing copies cancel in pairs. Solids can share an edge when the
incident faces use it equally in both directions. The report records the edge
count and sets `final.closed_for_winding` for a closed oriented surface.

```python
import trimesh

from vvox import MeshArrays, prepare_mesh, voxelize_mesh

mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
arrays = MeshArrays(vertices=mesh.vertices, faces=mesh.faces)
prepared = prepare_mesh(arrays, repair=True)

coarse = voxelize_mesh(prepared, pitch=0.1, outputs=("dense",))
fine = voxelize_mesh(prepared, pitch=0.05, outputs=("dense",))
```

Reusing `PreparedMesh` avoids repeating loading, cleanup, and repair. Integrating
frameworks that maintain their own neutral prepared-surface type can use
`validate_prepared_mesh(MeshArrays(...))`. That function validates without
cleanup, preserves arrays exactly, and rejects inputs that would need changes.

## Coordinates and units

`vvox` is unit-agnostic. Mesh vertices, `origin_xyz`, and `pitch` must already
use one coordinate system and one length unit. Apply unit conversion and affine
transforms before mesh preparation.

Public shapes and coordinates use `(x, y, z)` order:

- `shape_xyz=(nx, ny, nz)` gives the voxel count on each axis.
- `origin_xyz=(x0, y0, z0)` is the lower corner of voxel `(0, 0, 0)`.
- Voxel centers are located at `origin + pitch * (index + 0.5)`.
- `pitch` is a positive scalar, so grids contain cubic voxels.

## Auto-derived grids

`voxelize_mesh` derives a grid from the mesh axis-aligned bounding box and adds
`padding_voxels` on every side:

```python
from vvox import voxelize_mesh

result = voxelize_mesh(
    "input.3mf",
    pitch=0.05,
    padding_voxels=1,
    outputs=("dense", "sparse"),
    backend="auto",
)
```

This mode is convenient when the voxelized object defines its own grid.

## Caller-defined grids

Use `voxelize_mesh_on_grid` when a simulation, image volume, or other caller
already owns the grid:

```python
from vvox import voxelize_mesh_on_grid

result = voxelize_mesh_on_grid(
    "input.stl",
    shape_xyz=(128, 96, 64),
    origin_xyz=(-6.4, -4.8, -3.2),
    pitch=0.1,
    outputs=("dense",),
    backend="cpu",
)
```

The supplied shape, origin, and pitch are preserved exactly in result metadata.
Geometry outside the grid is clipped rather than causing the grid to expand.

## Dense and sparse results

Request `outputs=("dense",)`, `("sparse",)`, or both.

- `DenseGrid` stores occupancy as packed `uint64` words.
- `SparseBrickGrid` stores sorted active `8x8x8` brick coordinates and eight
  packed words per brick.
- `VoxelizationResult.to_numpy()` returns `uint8` occupancy and uses the dense
  representation when both are present.

```python
occupancy_xyz = result.to_numpy()  # shape (nx, ny, nz)
occupancy_zyx = result.to_numpy(order="zyx")  # shape (nz, ny, nx)
```

Sparse-only CPU operation does not allocate a complete dense result internally.
Expanding a sparse result with `to_numpy()` or `to_dense()` necessarily creates
a dense host array at that point.

Dense output is capped at approximately `1024^3` voxels. Sparse grids support
at most 4096 voxels per axis. Use `memory_limit_gb` to reject a job before its
estimated backend working set exceeds a caller-defined host or device budget.

## Reports and diagnostics

`result.repair_report` describes input inspection, cleanup actions, optional
repair, remaining issues, and before/after topology counts.

Each inspection includes a signed volume in the cube of the mesh's length
unit. `volume_change_fraction` compares the magnitudes of the initial and
final estimates. Open surfaces have an estimate that depends on the reference
point. The report gives this point as `volume_reference_xyz`. Preparation
uses the mean of boundary edge endpoints when present and keeps that reference
throughout repair. A single planar missing cap contributes zero volume about
this point. Oppositely wound components can cancel in the total.

Basic hole filling rejects a change greater than 50% in estimated volume
magnitude for an initially consistently wound surface. MeshFix rejects a
change greater than 1% relative to the input to that stage. The comparison
applies when the starting magnitude exceeds the numerical noise floor. Either
stage is also rejected when it closes the surface around no volume, as when
capping a flat open sheet. Preparation also checks the final surface for coincident caps and degenerate
faces. A rejected repair raises `InvalidMeshError` with the report attached.
`repair=False` uses basic cleanup alone.

`result.diagnostics` records:

- the selected backend and semantics version;
- float32 column and uncertainty counts;
- float64 and exact-resolution counts; and
- uncertainty reasons and any unresolved columns.

An unresolved column is never silently emitted as occupancy.

## Writing output files

Python results remain in memory unless explicitly written:

```python
from vvox.io import write_result

write_result(result, "output")
```

The writer creates:

- `metadata.json`, containing grid, repair, and diagnostic metadata;
- `dense.npz`, when dense output was requested; and
- `sparse_bricks.npz`, when sparse output was requested.

## Command-line interface

Auto-derived grid:

```console
vvox voxelize input.3mf --pitch 0.05 --backend auto --outputs dense,sparse --out-dir output
```

Caller-defined grid:

```console
vvox voxelize input.stl --pitch 0.1 --backend cpu --shape-xyz 128 96 64 --origin-xyz -6.4 -4.8 -3.2 --outputs dense --out-dir output
```

Useful options include:

- `--device INDEX` for CUDA device selection;
- `--memory-limit-gb N` for an estimated working-memory cap;
- `--padding-voxels N` in auto-grid mode; and
- `--no-repair` to accept only meshes that pass basic cleanup.

Run `vvox voxelize --help` for the complete interface. `--shape-xyz` and
`--origin-xyz` must be supplied together.

## CUDA runtime and cache behavior

The CUDA backend compiles its kernels with CuPy `RawModule`. A compatible NVIDIA
driver is still required even when CUDA runtime and NVRTC libraries were
installed by the CUDA extra.

On Windows, `vvox` discovers CUDA libraries under the active Python
environment's `Library` directory and uses it as `CUDA_PATH` when no valid CUDA
path is already configured.

On Linux, `vvox` uses the environment prefix as a toolkit location only when
its `bin` directory exists and it contains `bin/nvcc` or `include/cuda_runtime.h`.
In a plain pip virtual environment, CuPy can discover CUDA independently.

Before CuPy is imported, `vvox`:

1. preserves an explicitly supplied `CUPY_CACHE_DIR`;
2. otherwise uses `<sys.prefix>/.vvox-runtime/cupy-cache`; and
3. falls back to in-memory compilation with a process-temporary cache directory
   if the environment-local directory cannot be written.

`vvox` does not override the process-wide `TEMP` or `TMP` settings. Removing the
Python environment also removes its normal persistent CuPy cache.

To inspect CUDA visibility independently:

```console
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

## Troubleshooting

### No backend is available

Install the missing backend extra. A base-only installation intentionally has
no execution engine.

### CUDA is unavailable

Confirm the NVIDIA driver is compatible, CuPy can enumerate the intended
device, and the selected device index exists. Use `backend="cuda"` while
diagnosing so the error is not replaced by normal automatic CPU selection.

On Windows, CuPy can report `CUDA path could not be detected` when the CUDA
12 pip wheels put the runtime and compiler in separate directories. To check
kernel compilation and execution, run the [unit-cube example](../README.md#python-quick-start)
with `backend="cuda"`. The expected output is `64` followed by `cuda`.

### A mesh cannot be repaired

Inspect `MeshRepairReport` or the CLI repair summary. Install the `repair` extra
for advanced repair, or repair the source mesh in a dedicated geometry tool.
`--no-repair` is useful when an upstream workflow guarantees a validated mesh.

### CPU startup is slower on the first call

Numba compiles the CPU kernels on first use and stores them in `__pycache__`
next to the installed `vvox` modules. The first call after installing or
upgrading `vvox`, Numba, or Python can take a minute; later processes load the
compiled kernels in well under a second. If the installation directory is not
writable, Numba uses a per-user cache directory instead; `NUMBA_CACHE_DIR`
overrides both. Measure cold startup separately from steady-state execution.

## Semantics

See [voxelization-semantics.md](voxelization-semantics.md) for the signed-winding, boundary,
uncertainty, and exact-resolution contract.
