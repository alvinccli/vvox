# Voxelization Semantics (Version 2)

## Supported input domain

The winding rule requires a finite, oriented triangle surface with equal
forward and reverse uses of every edge. This includes closed components that
touch along an edge. The inspection reports such edges under
`nonmanifold_edge_count`. Its `watertight` flag retains the stricter
two-faces-per-edge definition. `closed_for_winding` reports directed closure.
Preparation also checks for duplicate and degenerate triangles. Open or
unbalanced surfaces require repair. Self-intersecting surfaces follow the
winding rule but are outside the guaranteed physical-solid domain.

World coordinates are transformed as `(world - origin) / pitch` in float64.
The relative coordinates are then rounded once to canonical float32 values used
by both production backends and by the exact resolver.

## Occupancy and boundaries

- Samples are voxel centers `(x + 0.5, y + 0.5, z + 0.5)`.
- A center is occupied when signed winding is nonzero or the center lies exactly
  on the represented surface.
- Projected shared edges use a half-open top-left ownership rule.
- Coincident crossings are grouped before winding is updated.
- Overlapping outward components remain filled where winding magnitude exceeds
  one.
- A consistently reversed nested component cancels the outer winding and can
  describe a cavity. Centers on either shell remain occupied.
- Reversing every triangle changes winding sign but not binary occupancy.
- Triangle ordering does not change occupancy.

Vertical faces receive explicit boundary handling. This matters when a voxel
center lies on a surface parallel to the +Z ray and cannot be represented as an
ordinary isolated crossing.

## Robust resolution cascade

Both production backends use the same three levels:

1. A float32 tiled fast path computes signed events and conservative uncertainty
   flags.
2. Flagged columns are recomputed in float64. With Numba installed this stage is
   batched and compiled; CUDA-only installations retain a correct Python
   fallback for rare flagged columns.
3. Residual depth, winding, or vertical-boundary cases are evaluated with
   Python `Fraction` values reconstructed from the canonical float32 inputs.

The final intervals replace the complete uncertain column in dense and sparse
outputs. On CUDA, the host serializes only those resolved intervals into compact
CSR arrays. Dedicated CUDA kernels then write dense words and mark/fill sparse
bricks before either result is transferred to the host. This avoids Python
mutation of the completed output and does not introduce a Numba requirement for
CUDA. An unresolved column is never silently emitted. Diagnostics record the
selected backend, semantic version, cascade counts, and uncertainty reasons.

### Numerical filters

The float32 predicates use the standard round-to-nearest model
`gamma(n) = n*u / (1 - n*u)`, where `u = 2^-24`. Projected orientations and edge
functions use a `gamma(8)` absolute-product bound. Crossing depths use a
`gamma(24)` accumulation bound plus an area-conditioning term
`4 * area_error / (abs(area) - area_error)`. A sign without positive error
margin, a depth whose error interval touches a voxel center, or crossing error
intervals that overlap is uncertain.

At level 2, subtraction and 2D orientation products of canonical float32
coordinates fit exactly in the float64 significand. Float64 therefore decides
projected area and top-left edge equalities exactly. Interpolated depths retain
a `gamma(24)` filter: a depth whose error interval touches a voxel center
advances to rational evaluation. Once every depth in a column is proved to lie
strictly between the same two centers as its exact value, the order of crossings
between two centers cannot change any center's winding, so level 2 does not
compare crossings with each other. A column whose crossings do not sum to zero
winding also advances to rational evaluation. Tests compare accepted fast
columns with the independent exact oracle on analytic and seeded inputs.

The CPU float32 path and the float64 and exact stages of both backends evaluate
a triangle only at column centers inside its closed projected bounding box. A
center outside that box can be neither inside the triangle nor on its
boundary, even when the projection is degenerate, so this changes no crossing.

## Versioning and diagnostics

This contract is identified as semantics version 2 independently of the `vvox`
distribution version. Persisted results contain `backend` and
`semantics_version: 2` in `voxelization_diagnostics`. Callers should use the
semantics version when comparing persisted results or qualifying a downstream
workflow.

## Backend selection

- `backend="cuda"` requires a working CUDA device and the `cuda` extra.
- `backend="cpu"` requires the `cpu` extra and `device=0`.
- `backend="auto"` probes the requested CUDA device, preferring CUDA when it is
  usable and otherwise selecting CPU.

Auto selection handles availability only. A CUDA compilation, out-of-memory, or
execution failure is returned to the caller and is not retried on CPU.
