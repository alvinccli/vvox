from __future__ import annotations

from enum import IntFlag

BRICK_SIZE = 8
TILE_SIZE = 16
SEMANTICS_VERSION = 2


class UncertaintyReason(IntFlag):
    NONE = 0
    PROJECTED_AREA = 1 << 0
    EDGE_FUNCTION = 1 << 1
    CROSSING_DEPTH = 1 << 2
    CROSSING_ORDER = 1 << 3
    COINCIDENT_CROSSING = 1 << 4
    WINDING_STATE = 1 << 5
    OUT_OF_RANGE = 1 << 6


# Retained only for v1 compatibility while the v2 exact resolver is introduced.
PARITY_FALLBACK_OFFSETS = (
    (1.0e-3, 0.0),
    (-1.0e-3, 0.0),
    (0.0, 1.0e-3),
    (0.0, -1.0e-3),
    (1.0e-3, 1.0e-3),
    (1.0e-3, -1.0e-3),
    (-1.0e-3, 1.0e-3),
    (-1.0e-3, -1.0e-3),
)
