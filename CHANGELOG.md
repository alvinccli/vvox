# Changelog

Notable user-facing changes to `vvox` are recorded here. The project follows
[Semantic Versioning](https://semver.org/) for its distribution version and
separately records voxelization semantics in result diagnostics.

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
