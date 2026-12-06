# Developing vvox

This guide covers the maintained development environment, repository layout,
verification commands, benchmark practice, and release preparation.

## Prerequisites

- Git
- micromamba, or a Python 3.11+ environment managed by another tool
- An NVIDIA driver only when running CUDA tests or benchmarks

The checked-in `environment.yml` is a reproducible high-level specification,
not a fully pinned lockfile. A later rebuild may select newer compatible
transitive dependencies.

## Create the maintained environment

From the repository root:

```console
micromamba create -y -p ./.micromamba -f environment.yml
```

The YAML installs the repository editable with `.[cpu,cuda,dev]`, including the
test, formatting, build, and package-validation tools. Source changes under
`src/vvox` are therefore visible immediately. Use `micromamba run` for portable
commands without depending on shell activation:

```console
micromamba run -p ./.micromamba python -c "import vvox; print(vvox.__file__)"
```

After changing dependencies or package metadata, refresh the editable install:

```console
micromamba run -p ./.micromamba python -m pip install -e ".[cpu,cuda,dev]"
```

Advanced repair is intentionally excluded from the default environment. Add it
only when developing or qualifying that path:

```console
micromamba run -p ./.micromamba python -m pip install -e ".[cpu,cuda,dev,repair]"
```

## Smaller development environments

A CPU-only contributor can use any Python 3.11+ environment:

```console
python -m pip install -e ".[cpu,dev]"
```

A CUDA-only environment can install:

```console
python -m pip install -e ".[cuda,dev]"
```

Importing `vvox` should succeed without either backend. Tests cover this lazy
dependency boundary.

## Repository layout

```text
src/vvox/
  pipeline.py          Public orchestration and grid/output validation
  mesh.py              Input loading, cleanup, repair, and grid conversion
  types.py             Public meshes, grids, reports, diagnostics, and results
  semantics.py         Shared semantic constants and uncertainty categories
  robust.py            Float64 and exact robust resolution
  _robust_numba.py     Compiled float64 stage, imported only with Numba
  _inspect_numba.py    Compiled mesh inspection, imported only with Numba
  backend.py           CUDA environment helpers and shared memory utilities
  kernels.py           CUDA source compiled by CuPy RawModule
  backends/
    base.py            Backend protocol and internal result boundary
    selection.py       Lazy availability probing and backend selection
    cpu.py             Numba CPU backend
    _cpu_numba.py      CPU kernels, imported only with Numba
    cuda.py            CuPy CUDA backend
  io.py                Explicit JSON/NPZ persistence
  cli.py               Command-line interface

tests/                 Unit, semantic, backend, and differential tests
benchmarks/            Reproducible benchmark driver and dated results
docs/                   Usage, design, semantics, and development guidance
```

Numba kernels live at module level in the `_*_numba.py` modules. A cached
kernel that captures another compiled function in a closure gets a new cache
key in every process, so Numba compiles it again on each first call.

Public orchestration should remain separate from backend-specific algorithms.
New public types belong in `types.py`; changes to occupancy meaning require an
update to `docs/voxelization-semantics.md` and the semantics version when
appropriate.

## Required checks

Run all commands from the repository root:

```console
micromamba run -p ./.micromamba python -m ruff check src tests benchmarks
micromamba run -p ./.micromamba python -m ruff format --check src tests benchmarks
micromamba run -p ./.micromamba python -m pytest -q --basetemp .vvox-runtime/pytest-temp tests
```

Apply Python formatting with:

```console
micromamba run -p ./.micromamba python -m ruff format src tests benchmarks
```

CUDA-dependent tests skip when no usable device is available. CPU-only changes
must still pass the complete non-CUDA suite. Changes to shared semantics or
output packing should be qualified on both backends before release.

## Testing strategy

The suite is layered deliberately:

1. Type and grid tests verify representation invariants.
2. Mesh tests verify copying, preparation, repair reporting, and prepared-mesh
   reuse.
3. Exact semantic tests cover boundaries, winding reversal, overlaps, cavities,
   and triangle-order invariance.
4. CPU tests compare production output with the exact evaluator and verify
   sparse-only and memory-limit behavior.
5. CUDA tests cover packing and robust overrides when hardware is available.
6. Differential tests require byte-identical CPU and CUDA packed outputs.
7. CLI and persistence tests verify public behavior and metadata.

Do not weaken an exact comparison to a tolerance merely to make CPU and CUDA
agree. If semantics intentionally change, update the written contract, expected
fixtures, diagnostics version, and migration notes together.

## CUDA development notes

`vvox` configures CUDA paths before importing CuPy. Unless a caller provides
`CUPY_CACHE_DIR`, compiled kernels are cached under:

```text
<sys.prefix>/.vvox-runtime/cupy-cache
```

If that directory is not writable, compilation uses memory plus a
process-temporary cache location. The package must not overwrite global `TEMP`
or `TMP` values.

When diagnosing CUDA availability independently:

```console
micromamba run -p ./.micromamba python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

Keep backend probing lightweight. Compiling the complete CUDA module is an
execution step, not an availability check.

## Benchmarks

The benchmark driver reports the first call separately from subsequent calls.
The default box case includes loading and preparing a temporary STL.

```console
micromamba run -p ./.micromamba python benchmarks/benchmark_vvox.py --backend cpu --extent 2 --pitch 0.05 --warmup 1 --repeats 5
```

Use `--shape torus` for a hollow ring or `--shape gyroid` for a thin, connected
sheet with internal channels. Both inputs are generated locally. Add
`--prepared` to build and prepare the mesh once before timing. Run matching
CPU and CUDA commands and compare the printed dense and sparse SHA-256 digests
at the same pitch. An existing JIT cache can shorten the first call.

Use `--backend cuda` for GPU measurements. Record hardware, Python, dependency
versions, grid shape, requested outputs, cold time, steady-state distribution,
and robust-resolution counts. Do not compare a cold backend measurement with a
warm one. Dated reference measurements live in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md).

## Documentation maintenance

- Keep `README.md` concise enough to serve as the package-index landing page.
- Put operational detail in `docs/usage.md`.
- Record durable architectural rationale in `docs/design.md`, not temporary
  implementation plans.
- Treat `docs/voxelization-semantics.md` as the normative occupancy contract.
- Clearly label benchmark results with their date and hardware.
- Use `vvox` consistently for the distribution, import, and CLI; retain the
  word `voxelizer` only as generic domain terminology.

## Build and release checks

Before publishing:

1. Confirm `pyproject.toml` contains the intended version.
2. Run Ruff and the complete available test matrix.
3. Build the source distribution and wheel:

   ```console
   micromamba run -p ./.micromamba python -m build --outdir .vvox-runtime/dist-check
   ```

4. Validate the package-index metadata and rendered README:

   ```console
   micromamba run -p ./.micromamba python -m twine check .vvox-runtime/dist-check/*
   ```

5. Inspect the wheel and confirm it contains the intended `vvox/` package and
   metadata. Confirm the source distribution contains the maintained
   documentation, tests, and benchmark driver.
6. Install the wheel in a clean environment and verify:

   ```console
   python -c "import vvox; print(vvox.__file__)"
   python -m vvox --help
   vvox --help
   ```

7. Verify the base import without CuPy or Numba, plus the CPU-only and CUDA-only
   dependency profiles that are available for the release platform.
8. Review `git status`, the built metadata, and the rendered package-index
   README before uploading.

Publishing, tagging, and pushing are separate release actions and should be
performed only after these checks pass.

### Publishing to the package indexes

Create a GitHub release for the version tag (for example, `v0.4.0`).
Attach the verified wheel, source distribution, and a `SHA256SUMS` file
listing both hashes with the bare distribution filenames. The
`release.yml` workflow downloads these exact files and checks their hashes.

Configure GitHub Trusted Publishing on TestPyPI and PyPI for repository
`alvinccli/vvox`, workflow `release.yml`, and the corresponding GitHub
environment (`testpypi` or `pypi`). For a new project, use a pending
publisher. [PyPI setup guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

Run the workflow on the release tag with `index=testpypi`. Check the project
page and install the wheel in a fresh environment. Once those checks pass,
run the same workflow on the same tag with `index=pypi`, then verify the
published version and file hashes on PyPI.

## Generated files

Local environments, build products, caches, test output, generated mesh files,
and result files are ignored by Git. Do not commit `.micromamba`, `.vvox-runtime`,
`build`, `dist`, `*.egg-info`, or Python/tool caches.
