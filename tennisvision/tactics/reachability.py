"""Interpretable time-to-reach baselines."""

import numpy as np

from .models import ReachabilityConfig


def _finite_point(point) -> np.ndarray | None:
    """Normalises a point and returns ``None`` when it is unavailable."""
    value = np.asarray(point, dtype=np.float64).reshape(-1)
    if value.size != 2 or not np.isfinite(value).all():
        return None
    return value


def time_to_reach_baseline(
    position_m,
    target_m,
    max_speed_m_s: float = 8.0,
) -> float:
    """Computes ``distance(position, target) / max_speed`` in seconds.

    ``max_speed_m_s`` is deliberately an explicit heuristic parameter. The
    function returns ``NaN`` instead of inventing a target or position when
    either input is missing or non-finite.
    """
    position = _finite_point(position_m)
    target = _finite_point(target_m)
    if position is None or target is None:
        return float("nan")
    if not np.isfinite(max_speed_m_s) or max_speed_m_s <= 0:
        return float("nan")
    return float(np.linalg.norm(target - position) / max_speed_m_s)


def _accelerating_travel_time(
    distance_m: float,
    initial_speed_m_s: float,
    max_speed_m_s: float,
    acceleration_m_s2: float,
) -> float:
    """Time for 1-D constant acceleration followed by capped motion."""
    if distance_m <= 0:
        return 0.0
    if acceleration_m_s2 <= 0:
        return distance_m / max_speed_m_s
    initial_speed_m_s = min(max(initial_speed_m_s, 0.0), max_speed_m_s)
    time_to_cap = (max_speed_m_s - initial_speed_m_s) / acceleration_m_s2
    distance_to_cap = (
        initial_speed_m_s * time_to_cap
        + 0.5 * acceleration_m_s2 * time_to_cap ** 2
    )
    if distance_m <= distance_to_cap:
        # Solve 0.5*a*t² + v0*t - d = 0.
        discriminant = initial_speed_m_s ** 2 + 2.0 * acceleration_m_s2 * distance_m
        return float(
            (-initial_speed_m_s + np.sqrt(max(0.0, discriminant)))
            / acceleration_m_s2
        )
    return float(time_to_cap + (distance_m - distance_to_cap) / max_speed_m_s)


def time_to_reach_dynamic(
    position_m,
    velocity_m_s,
    target_m,
    config: ReachabilityConfig | None = None,
) -> float:
    """Estimates reach time using position, velocity and target direction.

    The model is intentionally simple and interpretable: only the velocity
    component toward the target contributes to the initial travel speed; the
    player accelerates at a configured constant rate until ``max_speed``. A
    configurable penalty is added when the current velocity points away from
    the target. These are explicit heuristics, not validated physical
    parameters. Missing/non-finite velocity returns ``NaN`` so callers can
    fall back to the baseline model and mark which model was used.
    """
    config = config or ReachabilityConfig()
    config.validate()
    position = _finite_point(position_m)
    target = _finite_point(target_m)
    velocity = _finite_point(velocity_m_s)
    if position is None or target is None or velocity is None:
        return float("nan")

    delta = target - position
    distance = float(np.linalg.norm(delta))
    if distance == 0.0:
        return 0.0
    direction = delta / distance

    speed = float(np.linalg.norm(velocity))
    if speed > config.max_velocity_m_s:
        velocity = velocity * (config.max_velocity_m_s / speed)
        speed = config.max_velocity_m_s
    toward_speed = float(np.clip(np.dot(velocity, direction), 0.0,
                                 config.max_speed_m_s))
    travel_time = _accelerating_travel_time(
        distance, toward_speed, config.max_speed_m_s,
        config.acceleration_m_s2)

    if speed > 1e-9:
        alignment = float(np.dot(velocity, direction) / speed)
        away_penalty = config.direction_change_penalty_s * max(0.0, -alignment)
    else:
        away_penalty = 0.0
    return float(travel_time + away_penalty)
