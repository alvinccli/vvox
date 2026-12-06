# Changelog

Notable user-facing changes to `vvox` are recorded here. The project follows
[Semantic Versioning](https://semver.org/) for its distribution version and
separately records voxelization semantics in result diagnostics.

## 0.7.0 - 2026-12-06

- Remove `after_cleanup` from `MeshRepairReport` and from its `to_dict()`
  output. Without MeshFix it always equaled `final`. `fix_counts`,
  `issues_found` and the CLI summary now compare `initial` with `final`.
- Remove `attempted_repair` and `repair_backend` from `MeshRepairReport` and
  from its `to_dict()` output, including `mesh_repair` in `metadata.json`.
  They were always `false` and `null` after MeshFix was removed in 0.6.0.

## 0.6.0 - 2026-12-06

- Remove the optional MeshFix repair stage, the `repair` extra, the `repair`
  argument of `prepare_mesh`, `load_mesh`, `voxelize_mesh` and
  `voxelize_mesh_on_grid`, and the CLI `--no-repair` flag. MeshFix and
  pymeshfix are GPL-licensed, which does not fit the BSD-3-Clause license of
  `vvox`. A mesh that basic cleanup cannot close is now always rejected with a
  report. Callers that pass `repair=` must drop it. Reports keep
  `attempted_repair` and `repair_backend`, which are always `false` and
  `null`.
- Evaluate each triangle on the CPU only at the column centers inside its
  projected bounding box, sort crossings within each column, sweep each column
  in time proportional to its crossings, and pack dense and sparse words in
  parallel. Packed dense and sparse outputs match v0.4.0 and v0.5.0. CPU
  diagnostics can report fewer float32-uncertain columns because columns
  outside a triangle's bounding box are no longer flagged.
- Skip triangles whose projected bounding box misses the column center in the
  float64 stage, as the exact stage already did, and extract the occupied runs
  of all float64-resolved columns at once.
- Stop sending columns to exact arithmetic only because two float64 crossings
  lie close together. Each accepted depth is already proved to lie between the
  same voxel centers as its exact value, so crossing order cannot change
  occupancy. Diagnostics report more float64-resolved and fewer
  exact-resolved columns.
- Load compiled Numba kernels from the on-disk cache in new processes. They
  were previously compiled again in every process, which took about 25 s on
  the first CPU call.
- Speed up mesh inspection, with compiled kernels for meshes of 50,000 faces
  or more when Numba is installed.
- Refuse a mesh when hole filling closes it around no volume, such as a flat
  fan whose rim is a triangle or quad. Such a surface previously
  passed validation and voxelized to an empty grid.

## 0.5.0 - 2026-12-05

- Speed up prepared-mesh validation, CPU tile construction, exact column
  resolution, and dense and sparse NumPy expansion. CPU and CUDA matched the
  v0.4.0 packed outputs across the comparison benchmarks.
- Cancel opposite-facing duplicate triangles and weld imported vertices at a
  scale relative to the part. Accept edge-touching closed surfaces when the
  forward and reverse uses of each shared edge balance.
- Report directed closure and estimated volume changes during mesh preparation.
  Reject large estimated volume changes from basic hole filling and MeshFix.

## 0.4.0 - 2026-11-29

Initial public release of `vvox`.

### Added

- `vvox` distribution, Python package, and command-line interface.
- Numba CPU and CuPy CUDA backends behind one public API.
- Automatic backend selection with explicit CPU and CUDA modes.
- Version 2 signed-winding, boundary, and robust-resolution semantics.
- Auto-derived and caller-defined Cartesian grids.
- Bit-packed dense occupancy grids and sparse occupancy grids that store only
  active `8x8x8` voxel blocks.
- Reusable prepared meshes and validation-only prepared-surface re-entry.
- Structured repair reports and voxelization diagnostics.
- Environment-local CuPy kernel caching for named Conda, micromamba, and
  virtual environments.

### Changed

- Public arrays now use `(x, y, z)` order by default; `(z, y, x)` remains
  available explicitly.
- CUDA and Numba are optional backend dependencies rather than import-time
  requirements.
