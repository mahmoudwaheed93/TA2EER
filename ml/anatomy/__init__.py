"""3D anatomy and MakeHuman rig bone-anchor mapping package."""
from __future__ import annotations

from ml.anatomy.muscle_mapper import (
    CANONICAL_TO_BONE_ANCHORS,
    map_exercise_id_to_3d,
    map_muscles_to_3d,
)

__all__ = [
    "CANONICAL_TO_BONE_ANCHORS",
    "map_exercise_id_to_3d",
    "map_muscles_to_3d",
]
