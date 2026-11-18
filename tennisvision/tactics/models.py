"""Data models shared by the tactical feature extractors."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReachabilityConfig:
    """Explicit parameters for the interpretable reachability baselines.

    The values are modelling assumptions, not biomechanical measurements.
    ``max_speed_m_s`` is used by the requested distance/max-speed baseline.
    The dynamic variant additionally assumes a constant acceleration until
    the configured speed cap and adds a small penalty when the current
    velocity points away from the target.
    """

    max_speed_m_s: float = 8.0
    acceleration_m_s2: float = 4.0
    direction_change_penalty_s: float = 0.25
    max_velocity_m_s: float = 8.0

    def validate(self) -> None:
        """Raises ``ValueError`` when a parameter is not usable."""
        values = {
            "max_speed_m_s": self.max_speed_m_s,
            "acceleration_m_s2": self.acceleration_m_s2,
            "direction_change_penalty_s": self.direction_change_penalty_s,
            "max_velocity_m_s": self.max_velocity_m_s,
        }
        if any(not np.isfinite(value) for value in values.values()):
            raise ValueError("reachability parameters must be finite")
        if self.max_speed_m_s <= 0 or self.max_velocity_m_s <= 0:
            raise ValueError("speed limits must be positive")
        if self.acceleration_m_s2 < 0:
            raise ValueError("acceleration_m_s2 must be non-negative")
        if self.direction_change_penalty_s < 0:
            raise ValueError("direction_change_penalty_s must be non-negative")


@dataclass
class TacticalFeatures:
    """Frame/player-aligned arrays produced by tactical feature extraction.

    Arrays use shape ``(n_frames, 2, ...)`` where index 0 is player 1
    (near/bottom half in TennisVision's court convention) and index 1 is
    player 2 (far/top half). All distances are metres, velocities are m/s,
    directions are radians, and reachability times/margins are seconds.
    Missing numeric values are represented by ``NaN``; boolean arrays state
    explicitly whether a value is available.
    """

    frame_index: np.ndarray
    timestamp_s: np.ndarray
    segment_id: np.ndarray
    court_visible: np.ndarray
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    speeds_m_s: np.ndarray
    directions_rad: np.ndarray
    positional_scores_m2: np.ndarray
    positional_advantage_m2: np.ndarray
    target_positions_m: np.ndarray
    time_available_s: np.ndarray
    reach_time_baseline_s: np.ndarray
    reach_time_dynamic_s: np.ndarray
    reach_time_s: np.ndarray
    reachability_margin_s: np.ndarray
    position_valid: np.ndarray
    position_source: np.ndarray
    player_detection_confidence: np.ndarray
    court_fit_keypoints: np.ndarray
    court_ransac_inliers: np.ndarray
    court_inlier_rmse_m: np.ndarray
    velocity_valid: np.ndarray
    target_valid: np.ndarray
    reachability_valid: np.ndarray
    target_source: np.ndarray
    reachability_model: np.ndarray

    @property
    def n_frames(self) -> int:
        """Number of frames represented by the arrays."""
        return int(len(self.frame_index))
