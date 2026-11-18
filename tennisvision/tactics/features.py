"""Extraction of tactical features from metric player trajectories."""

from collections.abc import Sequence

import numpy as np

from ..geometry import COURT_MODEL_POINTS, NET_Y
from .models import ReachabilityConfig, TacticalFeatures
from .positional_advantage import carvalho_pa_index, carvalho_position_score
from .reachability import time_to_reach_baseline, time_to_reach_dynamic


def segment_ids_from_visibility(visible: Sequence[bool]) -> np.ndarray:
    """Assigns a non-negative id to each contiguous visible segment.

    Invisible frames receive ``-1``. The ids prevent velocity and target
    calculations from bridging a camera cut or a close-up.
    """
    visible = np.asarray(visible, dtype=bool)
    if visible.ndim != 1:
        raise ValueError("visible must be one-dimensional")
    ids = np.full(len(visible), -1, dtype=np.int64)
    current = -1
    for i, is_visible in enumerate(visible):
        if is_visible and (i == 0 or not visible[i - 1]):
            current += 1
        if is_visible:
            ids[i] = current
    return ids


def _positions_array(players_court: Sequence[dict]) -> np.ndarray:
    """Converts ``[{pid: (x, y)}, ...]`` to a NaN-filled numeric array."""
    positions = np.full((len(players_court), 2, 2), np.nan, dtype=np.float64)
    for i, frame in enumerate(players_court):
        if not frame:
            continue
        for pid in (1, 2):
            if pid not in frame:
                continue
            value = np.asarray(frame[pid], dtype=np.float64).reshape(-1)
            if value.size == 2 and np.isfinite(value).all():
                positions[i, pid - 1] = value
    return positions


def _position_quality(positions: np.ndarray, player_boxes) -> tuple[np.ndarray, np.ndarray]:
    """Preserves detection provenance; interpolated boxes have NaN confidence."""
    n_frames = len(positions)
    valid = np.isfinite(positions).all(axis=2)
    source = np.full((n_frames, 2), "missing", dtype=object)
    source[valid] = "unspecified"
    confidence = np.full((n_frames, 2), np.nan, dtype=np.float64)
    if player_boxes is None:
        return source, confidence
    if len(player_boxes) != n_frames:
        raise ValueError("player_boxes must match players_court")
    for i, frame in enumerate(player_boxes):
        for player in (1, 2):
            if not valid[i, player - 1] or player not in frame:
                continue
            box = np.asarray(frame[player], dtype=np.float64).reshape(-1)
            if box.size < 4 or not np.isfinite(box[:4]).all():
                continue
            if box.size < 5:
                continue  # older boxes carry no provenance
            if np.isfinite(box[4]):
                source[i, player - 1] = "detected"
                confidence[i, player - 1] = box[4]
            else:
                source[i, player - 1] = "interpolated"
    return source, confidence


def _court_quality(n_frames: int, courts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summarizes fit support and metric residuals of the final homography."""
    keypoint_count = np.full(n_frames, np.nan, dtype=np.float64)
    inlier_count = np.full(n_frames, np.nan, dtype=np.float64)
    rmse_m = np.full(n_frames, np.nan, dtype=np.float64)
    if courts is None:
        return keypoint_count, inlier_count, rmse_m
    if len(courts) != n_frames:
        raise ValueError("courts must match players_court")
    keypoint_count.fill(0)
    inlier_count.fill(0)
    for i, court in enumerate(courts):
        if court is None:
            continue
        points = np.asarray(court.keypoints_px, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) > len(COURT_MODEL_POINTS):
            raise ValueError("court keypoints must match the canonical model")
        valid = np.isfinite(points).all(axis=1)
        inliers = np.asarray(court.inliers, dtype=bool)
        if inliers.shape != (len(points),):
            raise ValueError("court inliers must match keypoints")
        support = valid & inliers
        keypoint_count[i] = int(valid.sum())
        inlier_count[i] = int(support.sum())
        if support.any():
            projected = court.to_court(points[support])
            errors = projected - COURT_MODEL_POINTS[:len(points)][support]
            if np.isfinite(errors).all():
                rmse_m[i] = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))
    return keypoint_count, inlier_count, rmse_m


def _timestamps(n_frames: int, fps: float, timestamps_s) -> np.ndarray:
    if timestamps_s is None:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive when timestamps are omitted")
        return np.arange(n_frames, dtype=np.float64) / fps
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if timestamps.shape != (n_frames,):
        raise ValueError("timestamps_s must match the number of frames")
    return timestamps


def estimate_player_kinematics(
    positions_m: np.ndarray,
    fps: float,
    window_s: float = 0.5,
    segment_ids: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes causal velocity, speed and direction for both players.

    A backward finite difference is used, so the feature at frame ``i`` does
    not use positions from later frames. The whole interval must be finite,
    belong to one camera segment and have strictly increasing timestamps;
    otherwise that velocity is unavailable instead of bridging a gap.
    """
    positions = np.asarray(positions_m, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[1:] != (2, 2):
        raise ValueError("positions_m must have shape (N, 2, 2)")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be positive")
    n_frames = len(positions)
    timestamps = _timestamps(n_frames, fps, timestamps_s)
    if segment_ids is None:
        visible = np.isfinite(positions).all(axis=(1, 2))
        segment_ids = segment_ids_from_visibility(visible)
    segment_ids = np.asarray(segment_ids, dtype=np.int64)
    if segment_ids.shape != (n_frames,):
        raise ValueError("segment_ids must match the number of frames")

    step = max(1, int(round(window_s * fps)))
    velocities = np.full_like(positions, np.nan)
    speeds = np.full((n_frames, 2), np.nan, dtype=np.float64)
    directions = np.full((n_frames, 2), np.nan, dtype=np.float64)
    for i in range(step, n_frames):
        j = i - step
        if segment_ids[i] < 0 or segment_ids[i] != segment_ids[j]:
            continue
        interval = positions[j:i + 1]
        times = timestamps[j:i + 1]
        if (not np.isfinite(times).all()
                or not np.all(np.diff(times) > 0)):
            continue
        for player in range(2):
            if not np.isfinite(interval[:, player]).all():
                continue
            dt = float(times[-1] - times[0])
            velocity = (positions[i, player] - positions[j, player]) / dt
            if not np.isfinite(velocity).all():
                continue
            velocities[i, player] = velocity
            speeds[i, player] = np.linalg.norm(velocity)
            if speeds[i, player] > 1e-12:
                directions[i, player] = np.arctan2(
                    velocity[1], velocity[0])
    return velocities, speeds, directions


def build_bounce_targets(
    ball_court: np.ndarray,
    bounces: Sequence[int],
    segment_ids: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds retrospective target series from detected ground bounces.

    A target is assigned only to the player on the bounce's side of the net,
    and only within the same visible court segment. This deliberately uses
    detected bounce positions, not airborne ball projections: a homography
    does not make an airborne ball's image point an interception point. The
    resulting feature is therefore an offline event-aligned diagnostic, not a
    causal real-time prediction at the hit frame.
    """
    ball_court = np.asarray(ball_court, dtype=np.float64)
    segment_ids = np.asarray(segment_ids, dtype=np.int64)
    if ball_court.ndim != 2 or ball_court.shape[1] != 2:
        raise ValueError("ball_court must have shape (N, 2)")
    if segment_ids.shape != (len(ball_court),):
        raise ValueError("segment_ids must match ball_court")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    targets = np.full((len(ball_court), 2, 2), np.nan, dtype=np.float64)
    available = np.full((len(ball_court), 2), np.nan, dtype=np.float64)
    source = np.full((len(ball_court), 2), "", dtype=object)
    valid_bounces = []
    for bounce in sorted(set(int(value) for value in bounces)):
        if (0 <= bounce < len(ball_court)
                and segment_ids[bounce] >= 0
                and np.isfinite(ball_court[bounce]).all()):
            valid_bounces.append(bounce)

    for frame in range(len(ball_court)):
        segment = segment_ids[frame]
        if segment < 0:
            continue
        future = [
            bounce for bounce in valid_bounces
            if bounce > frame and segment_ids[bounce] == segment
        ]
        if not future:
            continue
        bounce = future[0]
        player = 0 if ball_court[bounce, 1] >= NET_Y else 1
        targets[frame, player] = ball_court[bounce]
        available[frame, player] = (bounce - frame) / fps
        source[frame, player] = "detected_bounce_retrospective"
    return targets, available, source


def extract_tactical_features(
    players_court: Sequence[dict],
    fps: float,
    *,
    segment_ids: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
    target_positions_m: np.ndarray | None = None,
    time_available_s: np.ndarray | None = None,
    target_source: np.ndarray | None = None,
    ball_court: np.ndarray | None = None,
    bounces: Sequence[int] | None = None,
    config: ReachabilityConfig | None = None,
    velocity_window_s: float = 0.5,
    player_boxes: Sequence[dict] | None = None,
    courts: Sequence | None = None,
) -> TacticalFeatures:
    """Extracts all tactical arrays from already projected player tracks.

    Callers can provide explicit targets and available times. For the current
    pipeline, passing ``ball_court`` and ``bounces`` builds the optional
    retrospective target series from reliable ground contacts.
    """
    config = config or ReachabilityConfig()
    config.validate()
    positions = _positions_array(players_court)
    n_frames = len(positions)
    position_source, player_confidence = _position_quality(positions, player_boxes)
    court_keypoints, court_inliers, court_rmse = _court_quality(n_frames, courts)
    if segment_ids is None:
        visible = np.isfinite(positions).any(axis=(1, 2))
        segment_ids = segment_ids_from_visibility(visible)
    segment_ids = np.asarray(segment_ids, dtype=np.int64)
    if segment_ids.shape != (n_frames,):
        raise ValueError("segment_ids must match players_court")
    timestamps = _timestamps(n_frames, fps, timestamps_s)
    velocities, speeds, directions = estimate_player_kinematics(
        positions, fps, velocity_window_s, segment_ids, timestamps)

    scores = np.full((n_frames, 2), np.nan, dtype=np.float64)
    for i in range(n_frames):
        for player in range(2):
            scores[i, player] = carvalho_position_score(positions[i, player])
    pa = np.full(n_frames, np.nan, dtype=np.float64)
    for i in range(n_frames):
        pa[i] = carvalho_pa_index(positions[i, 0], positions[i, 1])
    pa_per_player = np.repeat(pa[:, None], 2, axis=1)

    if target_positions_m is None and ball_court is not None and bounces is not None:
        target_positions_m, time_available_s, target_source = (
            build_bounce_targets(ball_court, bounces, segment_ids, fps))
    if target_positions_m is None:
        target_positions = np.full_like(positions, np.nan)
    else:
        target_positions = np.asarray(target_positions_m, dtype=np.float64)
        if target_positions.shape != positions.shape:
            raise ValueError("target_positions_m must have shape (N, 2, 2)")
    if time_available_s is None:
        available = np.full((n_frames, 2), np.nan, dtype=np.float64)
    else:
        available = np.asarray(time_available_s, dtype=np.float64)
        if available.shape != (n_frames, 2):
            raise ValueError("time_available_s must have shape (N, 2)")
    if target_source is None:
        sources = np.full((n_frames, 2), "", dtype=object)
    else:
        sources = np.asarray(target_source, dtype=object)
        if sources.shape != (n_frames, 2):
            raise ValueError("target_source must have shape (N, 2)")

    position_valid = np.isfinite(positions).all(axis=2)
    velocity_valid = np.isfinite(velocities).all(axis=2)
    target_valid = np.isfinite(target_positions).all(axis=2)
    baseline = np.full((n_frames, 2), np.nan, dtype=np.float64)
    dynamic = np.full((n_frames, 2), np.nan, dtype=np.float64)
    chosen = np.full((n_frames, 2), np.nan, dtype=np.float64)
    margin = np.full((n_frames, 2), np.nan, dtype=np.float64)
    reach_valid = np.zeros((n_frames, 2), dtype=bool)
    model = np.full((n_frames, 2), "", dtype=object)
    for i in range(n_frames):
        for player in range(2):
            if not (position_valid[i, player] and target_valid[i, player]):
                continue
            baseline[i, player] = time_to_reach_baseline(
                positions[i, player], target_positions[i, player],
                config.max_speed_m_s)
            if velocity_valid[i, player]:
                dynamic[i, player] = time_to_reach_dynamic(
                    positions[i, player], velocities[i, player],
                    target_positions[i, player], config)
            if np.isfinite(dynamic[i, player]):
                chosen[i, player] = dynamic[i, player]
                model[i, player] = "dynamic"
            elif np.isfinite(baseline[i, player]):
                chosen[i, player] = baseline[i, player]
                model[i, player] = "baseline"
            if np.isfinite(chosen[i, player]) and np.isfinite(available[i, player]):
                margin[i, player] = available[i, player] - chosen[i, player]
                reach_valid[i, player] = True

    return TacticalFeatures(
        frame_index=np.arange(n_frames, dtype=np.int64),
        timestamp_s=timestamps,
        segment_id=segment_ids,
        court_visible=segment_ids >= 0,
        positions_m=positions,
        velocities_m_s=velocities,
        speeds_m_s=speeds,
        directions_rad=directions,
        positional_scores_m2=scores,
        positional_advantage_m2=pa_per_player,
        target_positions_m=target_positions,
        time_available_s=available,
        reach_time_baseline_s=baseline,
        reach_time_dynamic_s=dynamic,
        reach_time_s=chosen,
        reachability_margin_s=margin,
        position_valid=position_valid,
        position_source=position_source,
        player_detection_confidence=player_confidence,
        court_fit_keypoints=court_keypoints,
        court_ransac_inliers=court_inliers,
        court_inlier_rmse_m=court_rmse,
        velocity_valid=velocity_valid,
        target_valid=target_valid,
        reachability_valid=reach_valid,
        target_source=sources,
        reachability_model=model,
    )
