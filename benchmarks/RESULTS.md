# vvox Benchmark Snapshot

## Generated sheet gyroid

The sheet winds through a cube two units wide and repeats three times along
each axis. On the cube `[-1, 1]³`, the generator sets `u = 3πx + π/4` and
applies the same mapping to y and z for v and w. It selects
`|sin(u) cos(v) + sin(v) cos(w) + sin(w) cos(u)| < 0.4`, clips the sheet to
the cube, and triangulates its boundary using NumPy. The result is one
watertight surface with **241,824 triangles** and consistent winding. The
voxelizer samples this triangle mesh, whose boundary approximates the smooth
gyroid equation.
[Gyroid level-set equation (Eq. 1)](https://www.mdpi.com/2076-3417/12/4/2180)

![Occupied voxels of a sheet gyroid beside its central XY slice.](gyroid-preview.png)

To reproduce the resolution sweep, run these commands from a checkout or
unpacked source distribution with `vvox[cpu]` installed. For CUDA, install
`vvox[cuda]` and change `--backend cpu` to `--backend cuda`. All three
pitches use the same in-memory mesh. Its two-unit width spans 128, 256, and
512 voxels respectively, plus one padding voxel at each end of every axis.

```console
python benchmarks/benchmark_vvox.py --shape gyroid --extent 2 --pitch 0.015625 --prepared --backend cpu
python benchmarks/benchmark_vvox.py --shape gyroid --extent 2 --pitch 0.0078125 --prepared --backend cpu
python benchmarks/benchmark_vvox.py --shape gyroid --extent 2 --pitch 0.00390625 --prepared --backend cpu
```

Measured on 2026-11-29 on Windows with a Ryzen 5 1600X (12 Numba threads)
and GeForce GTX 1070 Ti (driver 577.00, CUDA runtime 12.9). The environment
used Python 3.11.15, NumPy 2.4.6, trimesh 5.0.0, Numba 0.66.0 and
CuPy 14.1.1. Each combination of pitch and backend ran in a fresh process
with empty compilation caches. The CPU and CUDA measurements ran in
sequence. Timing started after mesh preparation and included returning the
packed dense and sparse outputs to the host. The first call includes JIT
compilation. The warm median and range cover the next five calls. The driver
counted occupied voxels and hashed the packed outputs after timing. To
reproduce the cold-start setup, point `NUMBA_CACHE_DIR`, `CUPY_CACHE_DIR`,
and `CUDA_CACHE_PATH` at empty directories for each command.

| Pitch | Padded grid | Backend | First call (s) | Warm median (s) | Warm min–max (s) |
|---|---:|---|---:|---:|---:|
| 1/64 | 130³ | CPU | 42.4 | 8.91 | 8.65–9.03 |
| 1/64 | 130³ | CUDA | 42.6 | 4.04 | 3.97–4.22 |
| 1/128 | 258³ | CPU | 43.3 | 7.97 | 7.88–8.06 |
| 1/128 | 258³ | CUDA | 34.8 | 2.19 | 2.13–2.44 |
| 1/256 | 514³ | CPU | 47.3 | 13.28 | 13.20–13.71 |
| 1/256 | 514³ | CUDA | 32.5 | 4.97 | 4.94–5.01 |

Five GPU-utilization samples taken before each process ranged from 1% to 22%
across the sweep. Windows GPU-engine samples taken about every two seconds
during each run reported at most 0.9% CUDA utilization for any other process.
The 130³ baseline was remeasured alongside the finer grids. The earlier 130³
run recorded warm medians of 9.31 s on CPU and 3.90 s on CUDA.

The CPU and CUDA SHA-256 digests matched at every pitch for both the packed
dense words and the sparse brick coordinates and words.

### Gyroid timing breakdown

Both backends cast one ray per XY column. They retry uncertain float32
results in float64 and use the same CPU routine for any column that still
needs exact arithmetic.

| Pitch | Float32 uncertain (CPU / CUDA) | Resolved by exact arithmetic (CPU / CUDA) |
|---|---:|---:|
| 1/64 | 116 / 116 | 18 / 18 |
| 1/128 | 1,399 / 1,400 | 23 / 23 |
| 1/256 | 10,569 / 10,571 | 86 / 86 |

Each ray gets its candidate triangles from a tile of 16 × 16 columns.
Halving the pitch gives each tile one-quarter of its previous area in the
XY plane. In a separate CPU pass, the average number of candidates per ray
fell from 4,139 at 130³ to 1,256 at 258³ and 419 at 514³.
The 18 rays that needed exact arithmetic at 130³ averaged 2,208 triangle
checks each. The 23 such rays at 258³ averaged 875, bringing the total
down from 39,738 to 20,117. At 514³, the CPU pass counted 35,473 exact
checks across 86 rays.

A separate profile measured three warm calls per grid and backend on the same
prepared gyroid. For each call, the profiler summed the time spent in
`exact_column_intervals` and subtracted it from the total to get the rest of
the call. The table gives the median for each component.

| Backend | Timed component | 130³ (s) | 258³ (s) |
|---|---|---:|---:|
| CPU | Exact triangle checks | 3.71 | 1.93 |
| CPU | Rest of call | 5.30 | 5.96 |
| CUDA | Exact triangle checks | 3.72 | 1.90 |
| CUDA | Rest of call | 0.13 | 0.27 |

Both backends saved about 1.8 seconds on exact checks, more than the extra
time each spent on the rest of the call.

### Gyroid output sizes and slice

| Pitch | Grid | Occupied voxels | Active bricks | Packed dense bytes | Sparse bytes |
|---|---:|---:|---:|---:|---:|
| 1/64 | 130³ | 531,439 | 4,194 | 274,632 | 318,744 |
| 1/128 | 258³ | 4,244,696 | 21,120 | 2,146,696 | 1,605,120 |
| 1/256 | 514³ | 34,042,682 | 117,838 | 16,974,600 | 8,955,688 |

The byte counts measure the returned arrays. At the coarsest pitch, the
packed dense array is smaller. At the finest pitch, the sparse brick
coordinates and words together use about 53% of the packed dense storage.

To inspect the slice in the preview, start Python from the `benchmarks/`
directory of a checkout or source distribution with `vvox[cpu]` installed.

```python
from benchmark_vvox import generate_gyroid
from vvox import voxelize_mesh

result = voxelize_mesh(generate_gyroid(2), pitch=1 / 64, backend="cpu")
occupancy = result.to_numpy()  # axes are x, y, z
middle_xy = occupancy[:, :, occupancy.shape[2] // 2]
print(int(middle_xy.sum()))  # 5,152 occupied voxels in the central slice
```

## Generated torus

![Occupied voxels form a hollow torus. The middle XY slice shows a solid ring around an empty center.](torus-preview.png)

The image shows the occupied voxels from the
[fixed-grid README example](../README.md#a-hollow-shape-on-a-fixed-grid).
The right panel shows `occupancy[:, :, 64]` on that `128 × 128 × 128` grid.

The driver generates a torus with 8,192 triangles from two radii, 0.875 and
0.125, using 128 segments around the ring and 32 around its tube. From a
checkout or unpacked source distribution, run the CPU case with `vvox[cpu]`
or the GPU case with `vvox[cuda]` and a compatible NVIDIA GPU.

```console
python benchmarks/benchmark_vvox.py --shape torus --extent 2 --prepared --pitch 0.0078125 --backend cpu
python benchmarks/benchmark_vvox.py --shape torus --extent 2 --prepared --pitch 0.0078125 --backend cuda
```

Measured on 2026-11-28 on Windows with a Ryzen 5 1600X (12 Numba threads)
and a GeForce GTX 1070 Ti (driver 577.00, CUDA runtime 12.9). The environment
used Python 3.11.15, NumPy 2.4.6, trimesh 5.0.0, Numba 0.66.0 and CuPy
14.1.1. Each row used a fresh process and fresh compilation-cache directories.
Mesh generation and preparation finished before timing. Each timed call
voxelized the prepared mesh on an automatically fitted grid with one voxel of
padding per side and returned dense and sparse arrays to the host. Warm times
cover the five calls after the first.

| Pitch | Grid (XYZ) | Backend | First call (s) | Warm median (ms) | Warm min–max (ms) |
|---|---|---|---:|---:|---:|
| 1/64 | 130 × 130 × 18 | CPU | 42.1 | 278.7 | 260.6–304.5 |
| 1/64 | 130 × 130 × 18 | CUDA | 38.6 | 13.5 | 12.8–116.6 |
| 1/128 | 258 × 258 × 34 | CPU | 38.3 | 403.7 | 400.4–430.6 |
| 1/128 | 258 × 258 × 34 | CUDA | 31.5 | 145.5 | 132.5–161.2 |

Both backends filled 70,888 voxels at the coarser pitch and 563,464 at the
finer pitch. At each pitch their SHA-256 digests matched for both the packed
dense words and the sparse brick coordinates and words. Both backends flagged
8 numerically uncertain columns at the coarser pitch and 24 at the finer pitch.
The float64 stage resolved all of them. At the finer pitch
the dense array used 282,904 bytes and the sparse arrays used 141,056 bytes
for 1,856 active bricks. These sizes measure returned array storage.

## Public pipeline, 2-unit box at pitch 0.05

Measured 2026-08-03 on Windows with Python 3.11.15, CUDA runtime 12.9, and an
NVIDIA GeForce GTX 1070 Ti. Times include STL loading and mesh preparation.
Grid shape is `42 x 42 x 42` (74,088 voxels); outputs are dense plus sparse.
Each steady result is the median of five calls after the first call.

| Backend | Cold | Steady median | Uncertain columns |
|---|---:|---:|---:|
| CUDA | 6.799 s | 9.340 ms | 0 / 1,764 |
| CPU | 19.037 s | 10.699 ms | 0 / 1,764 |

Cold time includes CuPy `RawModule` or Numba compilation and cache population.
The benchmark script reports cold and steady timings separately.

Commands:

```powershell
.\.micromamba\python.exe benchmarks\benchmark_vvox.py --backend cuda --extent 2 --pitch 0.05 --warmup 1 --repeats 5
.\.micromamba\python.exe benchmarks\benchmark_vvox.py --backend cpu --extent 2 --pitch 0.05 --warmup 1 --repeats 5
```

## Thinker STL resolution sweep and on-device override packing

This historical run from 2026-08-04 used an external `thinker.stl` file
(191,132 triangles) on the same Windows and GTX 1070 Ti setup. Mesh preparation was
performed once. Both backends were warmed before measurement, and each reported
time is the median of three direct backend calls. Timings include dense and
sparse construction plus output transfer, but exclude STL loading, mesh repair,
and initial CuPy/Numba compilation.

The target is the longest grid axis including one padding voxel on each side.
The 128 pitch was moved one representable float upward so `ceil` produces the
intended 128-voxel axis rather than 129 due solely to division roundoff.

| Target | Actual grid | CUDA median | CPU median | CUDA speedup | Uncertain CUDA / CPU |
|---:|---|---:|---:|---:|---:|
| 128 | `96 x 66 x 128` | 0.118 s | 3.418 s | 28.9x | 264 / 264 |
| 256 | `191 x 130 x 256` | 0.033 s | 3.543 s | 105.9x | 88 / 88 |
| 512 | `381 x 259 x 512` | 0.219 s | 4.014 s | 18.3x | 620 / 621 |
| 1024 | `762 x 517 x 1024` | 1.302 s | 7.314 s | 5.6x | 5,732 / 5,726 |

The small-grid CUDA timings are not monotonic because the 128 grid sends three
times as many columns through robust host resolution as the 256 grid. CPU time
at these sizes is dominated by deterministic triangle-to-tile candidate
construction.

At every resolution, CPU and CUDA produced byte-identical dense packed words,
sparse brick coordinates, and sparse brick payloads. The different uncertainty
counts at 512 and 1024 reflect conservative backend-specific fast filters; all
flagged columns were resolved before packing, so the final occupancy remained
identical.
