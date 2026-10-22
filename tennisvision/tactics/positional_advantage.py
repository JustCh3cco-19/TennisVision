"""Carvalho-inspired geometric positional advantage."""

import numpy as np

from ..geometry import COURT_WIDTH_DOUBLES, NET_Y


def _point_or_nan(position_m) -> np.ndarray:
    """Returns a finite 2-D point or an all-NaN point."""
    point = np.asarray(position_m, dtype=np.float64).reshape(-1)
    if point.size != 2 or not np.isfinite(point).all():
        return np.array([np.nan, np.nan], dtype=np.float64)
    return point


def carvalho_position_score(
    position_m,
    court_width_m: float = COURT_WIDTH_DOUBLES,
    net_y_m: float = NET_Y,
    center_line_weight: float = 2.0,
) -> float:
    """Computes the individual geometric position score ``P`` in m².

    The model from Carvalho et al. (2013) is

    ``P = (2 * dcl)² + dn²``

    where ``dcl`` is the absolute distance to the court center line and
    ``dn`` is the absolute distance to the net. The absolute values make the
    score invariant to a left/right reflection of the court. This is a
    geometric score, not a calibrated probability.

    Args:
        position_m: Player position ``(x, y)`` in metric court coordinates.
        court_width_m: Doubles-court width in metres.
        net_y_m: Net coordinate in the repository's court frame.
        center_line_weight: Dimensionless lateral weighting; Carvalho uses 2.

    Returns:
        ``P`` in m², or ``NaN`` when the position is unavailable.
    """
    point = _point_or_nan(position_m)
    if not np.isfinite(point).all():
        return float("nan")
    if (not np.isfinite(court_width_m) or not np.isfinite(net_y_m)
            or not np.isfinite(center_line_weight)):
        return float("nan")
    dcl = abs(point[0] - court_width_m / 2.0)
    dn = abs(point[1] - net_y_m)
    return float((center_line_weight * dcl) ** 2 + dn ** 2)


def carvalho_pa_index(
    near_position_m,
    far_position_m,
    court_width_m: float = COURT_WIDTH_DOUBLES,
    net_y_m: float = NET_Y,
    center_line_weight: float = 2.0,
) -> float:
    """Returns the signed ``PA = P_near - P_far`` difference in m².

    This preserves the sign convention reported by Carvalho et al.: a
    negative value means the near player has the lower geometric score, while
    a positive value means the far player has the lower score. Swapping only
    the left/right court sides leaves the index unchanged because both scores
    use distance to the center line, not a signed x-coordinate.
    """
    near = carvalho_position_score(
        near_position_m, court_width_m, net_y_m, center_line_weight)
    far = carvalho_position_score(
        far_position_m, court_width_m, net_y_m, center_line_weight)
    if not (np.isfinite(near) and np.isfinite(far)):
        return float("nan")
    return float(near - far)
