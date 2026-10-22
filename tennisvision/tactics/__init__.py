"""Interpretable tactical features computed from TennisVision outputs.

The tactical package contains no detector or video I/O code. Its numerical
functions operate on metric court positions and can therefore be tested with
small synthetic arrays without loading YOLO or opening a video.
"""

from .export import export_tactical_csv
from .features import (
    extract_tactical_features,
    segment_ids_from_visibility,
)
from .models import ReachabilityConfig, TacticalFeatures
from .positional_advantage import (
    carvalho_pa_index,
    carvalho_position_score,
)
from .reachability import (
    time_to_reach_baseline,
    time_to_reach_dynamic,
)

__all__ = [
    "ReachabilityConfig",
    "TacticalFeatures",
    "carvalho_pa_index",
    "carvalho_position_score",
    "extract_tactical_features",
    "export_tactical_csv",
    "segment_ids_from_visibility",
    "time_to_reach_baseline",
    "time_to_reach_dynamic",
]
