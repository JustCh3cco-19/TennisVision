"""Structured CSV export for tactical feature arrays."""

import csv
import math
from pathlib import Path

import numpy as np

from .models import TacticalFeatures


TACTICAL_COLUMNS = [
    "video_id",
    "frame_index",
    "timestamp_s",
    "segment_id",
    "court_visible",
    "player_id",
    "player_side",
    "x_m",
    "y_m",
    "position_valid",
    "position_source",
    "player_detection_confidence",
    "court_fit_keypoints",
    "court_ransac_inliers",
    "court_inlier_rmse_m",
    "vx_m_s",
    "vy_m_s",
    "speed_m_s",
    "speed_kmh",
    "direction_rad",
    "direction_deg",
    "velocity_valid",
    "positional_score_m2",
    "positional_advantage_index_m2",
    "target_x_m",
    "target_y_m",
    "target_valid",
    "target_source",
    "time_available_s",
    "reach_time_baseline_s",
    "reach_time_dynamic_s",
    "reach_time_s",
    "reachability_model",
    "reachability_margin_s",
    "reachability_valid",
]


def _value(value):
    """Converts NaN numeric values to empty CSV fields."""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return float(value)
    return value


def tactical_rows(features: TacticalFeatures, video_id: str = "") -> list[dict]:
    """Builds one export row per frame and player."""
    rows = []
    for i in range(features.n_frames):
        for player in range(2):
            row = {
                "video_id": video_id,
                "frame_index": int(features.frame_index[i]),
                "timestamp_s": features.timestamp_s[i],
                "segment_id": (int(features.segment_id[i])
                                if features.segment_id[i] >= 0 else ""),
                "court_visible": int(features.court_visible[i]),
                "player_id": player + 1,
                "player_side": "near" if player == 0 else "far",
                "x_m": features.positions_m[i, player, 0],
                "y_m": features.positions_m[i, player, 1],
                "position_valid": int(features.position_valid[i, player]),
                "position_source": features.position_source[i, player],
                "player_detection_confidence": (
                    features.player_detection_confidence[i, player]),
                "court_fit_keypoints": (int(features.court_fit_keypoints[i])
                                         if np.isfinite(features.court_fit_keypoints[i])
                                         else ""),
                "court_ransac_inliers": (int(features.court_ransac_inliers[i])
                                         if np.isfinite(features.court_ransac_inliers[i])
                                         else ""),
                "court_inlier_rmse_m": features.court_inlier_rmse_m[i],
                "vx_m_s": features.velocities_m_s[i, player, 0],
                "vy_m_s": features.velocities_m_s[i, player, 1],
                "speed_m_s": features.speeds_m_s[i, player],
                "speed_kmh": features.speeds_m_s[i, player] * 3.6,
                "direction_rad": features.directions_rad[i, player],
                "direction_deg": (np.degrees(features.directions_rad[i, player])
                                   if np.isfinite(features.directions_rad[i, player])
                                   else np.nan),
                "velocity_valid": int(features.velocity_valid[i, player]),
                "positional_score_m2": features.positional_scores_m2[i, player],
                "positional_advantage_index_m2": (
                    features.positional_advantage_m2[i, player]),
                "target_x_m": features.target_positions_m[i, player, 0],
                "target_y_m": features.target_positions_m[i, player, 1],
                "target_valid": int(features.target_valid[i, player]),
                "target_source": features.target_source[i, player],
                "time_available_s": features.time_available_s[i, player],
                "reach_time_baseline_s": features.reach_time_baseline_s[i, player],
                "reach_time_dynamic_s": features.reach_time_dynamic_s[i, player],
                "reach_time_s": features.reach_time_s[i, player],
                "reachability_model": features.reachability_model[i, player],
                "reachability_margin_s": features.reachability_margin_s[i, player],
                "reachability_valid": int(features.reachability_valid[i, player]),
            }
            rows.append({key: _value(value) for key, value in row.items()})
    return rows


def export_tactical_csv(
    features: TacticalFeatures,
    path: str | Path,
    video_id: str = "",
) -> Path:
    """Writes tactical rows to CSV and returns the resolved output path."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TACTICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(tactical_rows(features, video_id=video_id))
    return output
