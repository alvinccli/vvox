from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vvox.types import MeshRepairReport


class VoxelizerError(RuntimeError):
    """Base error for all voxelizer failures."""


class MissingDependencyError(VoxelizerError):
    """Raised when an optional runtime dependency is unavailable."""


class InvalidMeshError(VoxelizerError):
    """Raised when an input mesh is unsupported or invalid."""

    def __init__(self, message: str, *, repair_report: MeshRepairReport | None = None):
        super().__init__(message)
        self.repair_report = repair_report


class MemoryLimitError(VoxelizerError):
    """Raised when the requested voxelization exceeds configured limits."""


class UnsupportedOutputError(VoxelizerError):
    """Raised when the requested output mode is unsupported."""
