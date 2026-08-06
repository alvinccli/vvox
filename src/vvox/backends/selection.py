from __future__ import annotations

from typing import Literal

from vvox.backend import get_cupy
from vvox.backends.base import VoxelizationBackend
from vvox.backends.cuda import CudaBackend
from vvox.errors import MissingDependencyError, VoxelizerError

BackendName = Literal["auto", "cuda", "cpu"]


def select_backend(
    backend: BackendName | str = "auto", *, device: int = 0
) -> VoxelizationBackend:
    requested = str(backend).strip().lower()
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("backend must be one of: auto, cuda, cpu")
    device = int(device)

    if requested == "cuda":
        available, reason = cuda_available(device)
        if not available:
            raise MissingDependencyError(
                f"CUDA backend is unavailable: {reason}. "
                "Install it with 'pip install vvox[cuda]' and verify the CUDA driver."
            )
        return CudaBackend(device=device)

    if requested == "cpu":
        if device != 0:
            raise ValueError(
                "device applies only to CUDA; backend='cpu' requires device=0"
            )
        from vvox.backends.cpu import CpuBackend, cpu_available

        available, reason = cpu_available()
        if not available:
            raise MissingDependencyError(str(reason))
        return CpuBackend()

    cuda_ok, cuda_reason = cuda_available(device)
    if cuda_ok:
        return CudaBackend(device=device)
    if device != 0:
        raise VoxelizerError(
            f"CUDA device {device} is unavailable ({cuda_reason}); automatic CPU "
            "selection requires the default device=0"
        )

    from vvox.backends.cpu import CpuBackend, cpu_available

    cpu_ok, cpu_reason = cpu_available()
    if cpu_ok:
        return CpuBackend()
    raise MissingDependencyError(
        "No voxelization backend is available. "
        f"CUDA: {cuda_reason}. CPU: {cpu_reason}. "
        "Install 'vvox[cpu]' or 'vvox[cuda]'."
    )


def cuda_available(device: int = 0) -> tuple[bool, str | None]:
    try:
        cp = get_cupy()
    except Exception as exc:
        return False, str(exc)
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
        if device < 0 or device >= count:
            return False, f"requested device {device}, but {count} CUDA device(s) exist"
        with cp.cuda.Device(device):
            probe = cp.empty(1, dtype=cp.uint8)
            del probe
        return True, None
    except Exception as exc:
        return False, f"CUDA initialization failed: {exc}"
