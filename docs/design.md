# Design decisions

This document records the durable architectural decisions behind `vvox`. It
describes why the public behavior is structured as it is; the exact occupancy
rules remain normative in
[voxelization-semantics.md](voxelization-semantics.md).

## Design goals

`vvox` is designed to provide:

- one predictable binary-occupancy contract across CPU and CUDA;
- reliable behavior on boundary-aligned and numerically ambiguous geometry;
- useful dense and sparse representations without coupling callers to a
  backend;
- explicit ownership of mesh preparation, grids, units, and file output; and
- optional acceleration dependencies that do not burden unrelated imports.

It is not a unit-conversion system, scene graph, material voxelizer, signed
distance field generator, or general-purpose mesh editor.

## Public identity is uniform

The distribution, Python import, and command-line program all use `vvox`:

```text
Distribution: vvox
Import:       vvox
CLI:          vvox
```

The same name is used in installation commands, examples, imports, error
messages, and executable discovery.

**Advantage:** users learn one name, and tooling can identify the distribution,
module, and executable without translating between separate labels.

## Preparation is an explicit reusable boundary

Loading, normalization, cleanup, and voxelization are distinct
operations. `prepare_mesh(...)` returns an immutable `PreparedMesh` that can be
reused on multiple grids. `validate_prepared_mesh(...)` supports frameworks
that already own a neutral prepared-surface representation and rejects any
input that would require cleanup.

**Advantages:** expensive preparation is performed once; downstream systems can
compare or branch from exactly the same geometry; and validation-only handoffs
cannot silently modify caller-owned arrays.

## The caller owns units, transforms, and fixed grids

`vvox` treats coordinates and pitch as values in one caller-defined coordinate
system. It does not infer physical units or apply application-level transforms.
The auto-grid API is convenient for standalone work, while the fixed-grid API
preserves a caller's shape, origin, and pitch.

**Advantages:** transforms are not accidentally applied twice, simulations can
retain authority over their physical grid, and persisted metadata is directly
comparable to the caller's model.

## Backends are optional and selected behind one contract

CPU and CUDA implement a coarse backend protocol and return the same public
result types. Backend dependencies are imported lazily:

- Numba is required only for CPU execution.
- CuPy and CUDA are required only for CUDA execution.
- Importing `vvox` initializes neither backend.

`backend="auto"` falls back only when CUDA is unavailable. It does not retry a
failed CUDA job on CPU after compilation or execution begins.

**Advantages:** CPU-only and CUDA-only environments stay small, application
startup has no hidden CUDA side effects, and execution failures remain visible
instead of being masked by a potentially expensive rerun.

## CPU and CUDA share versioned semantics, not identical implementations

Both backends obey semantics version 2, but each can use a device-appropriate
memory layout and execution strategy. Correctness is established through a
written contract, an independent exact evaluator, analytic tests, and
byte-for-byte CPU/CUDA comparisons.

**Advantage:** backends can be optimized independently without redefining what
an occupied voxel means.

## Signed winding defines occupancy

V2 uses nonzero signed winding rather than whole-mesh odd/even parity. Shared
edges have deterministic ownership, coincident crossings are grouped, and
centers on the surface are occupied.

**Advantages:** overlapping outward components remain filled, reversed nested
components can represent cavities, whole-mesh winding reversal leaves binary
occupancy unchanged, and boundary-aligned cases have an explicit answer.

See [voxelization-semantics.md](voxelization-semantics.md) for the complete
normative rules.

## Numerical ambiguity is resolved progressively

The normal path uses float32, matching accelerator-friendly coordinates and
storage. Conservative filters mark any column whose rounded predicates could
change the semantic result. Only those columns advance through:

1. float32 fast execution;
2. bounded float64 evaluation; and
3. exact rational evaluation reconstructed from canonical float32 inputs.

Resolved intervals replace the complete ambiguous column before outputs are
finalized. An unresolved column is an error, not an approximate result.

**Advantages:** ordinary geometry remains fast, difficult geometry receives a
stronger calculation only where needed, and tolerance tuning cannot silently
change occupancy.

## Dense and sparse outputs are first-class

Dense occupancy is stored in packed `uint64` words. Sparse occupancy uses
sorted active `8x8x8` bricks with packed payloads. Both representations use the
same grid metadata and expand to the same public `(x, y, z)` array order.

The backend contract does not require a global intermediate hit list. Each
backend can build outputs using its own efficient internal representation.

**Advantages:** packed dense storage reduces memory, sparse-only CPU jobs avoid
a full dense result, and CUDA does not need unnecessary full-grid transfers to
the host.

## Cleanup is conservative and reported

Import normalization and safe cleanup are part of normal mesh preparation.
`vvox` does not attempt larger repairs such as remeshing or closing large holes,
which can change the geometry substantially. A mesh that cleanup cannot make
closed and consistently wound is rejected so it can be repaired at its source.
Every preparation returns a structured report describing inspections, actions,
and remaining issues.

**Advantages:** `vvox` needs no heavyweight or copyleft repair stack, callers
can audit every geometry change, and irreparable inputs fail with actionable
context instead of being silently reshaped.

## Python execution is in-memory; persistence is explicit

Voxelization functions return objects and do not write files. Persistence is
performed only by the CLI or an explicit `vvox.io.write_result(...)` call.

**Advantages:** library use has no unexpected output side effects, callers can
choose their own storage system, and CLI workflows still receive a stable
metadata plus NPZ representation.

## Diagnostics are part of reproducibility

Results record the selected backend, semantics version, uncertainty counts,
resolver counts, and reason categories. Persisted metadata includes these
diagnostics when available.

**Advantages:** backend choice and numerical work are observable, regression
reports can distinguish semantics changes from performance changes, and unusual
geometry can be investigated without reproducing internal state manually.

## CUDA cache state belongs to the Python environment

When a caller has not configured `CUPY_CACHE_DIR`, `vvox` uses
`<sys.prefix>/.vvox-runtime/cupy-cache`. If that location is not writable, it
uses in-memory compilation with a process-temporary cache directory. Explicit
caller settings always take precedence, and process-wide `TEMP` and `TMP` are
not changed.

**Advantages:** named Conda and virtual environments behave consistently, cache
state is removed with the environment, and `vvox` does not create a permanent
package-specific directory in the user's home or interfere with other CUDA
clients' temporary directories.

## Memory limits are checked before large allocations

Each backend estimates its own working set, and `memory_limit_gb` is applied to
host memory for CPU and device memory for CUDA. Dense and sparse shapes also
have explicit safety limits.

**Advantage:** oversized jobs fail early with a backend-specific explanation
rather than relying on an allocator or operating-system failure.

## Tradeoffs retained deliberately

- The exact resolver prioritizes correctness over speed for rare ambiguous
  columns.
- In-memory cache fallback may require CUDA kernel recompilation in a new
  process.
- Binary occupancy does not represent partial-volume fractions, materials, or
  signed distance.
- Cubic scalar pitch keeps CPU/CUDA semantics and storage simple; anisotropic
  grids must be handled by a higher-level resampling workflow.
- Auto selection is convenient, but reproducible performance measurements
  should choose a backend explicitly.
