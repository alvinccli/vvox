# vvox Benchmark Snapshot

Measured 2026-08-03 on Windows with Python 3.11.15, CUDA runtime 12.9, and an
NVIDIA GeForce GTX 1070 Ti. Times include mesh loading and preparation unless a
section says otherwise. These are development measurements, not portable
hardware guarantees.

## Public pipeline, 2-unit box at pitch 0.05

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

Measured 2026-08-04 with `thinker.stl` (191,132 triangles). Mesh preparation was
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
