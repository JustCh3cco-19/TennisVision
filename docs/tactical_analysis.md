# Tactical analysis: first interpretable baseline

This document describes the first tactical-analysis stage added to
TennisVision. It consumes outputs already produced by the existing pipeline;
it does not run YOLO, change the detector caches, or replace the current
statistics and rendering code.

## Position in the pipeline

The existing pipeline is:

```text
video -> court keypoints/homographies -> player tracking -> ball trajectory
      -> metric projection -> hit/bounce events -> statistics/rendering
```

The tactical stage is optional and is inserted after metric player projection
and event detection:

```text
players_court + player boxes + court fits + court-visible segments + detected bounces
    -> tactical feature extraction -> optional CSV export
```

`players_court` is a list indexed by frame. Each entry is a dictionary
`{1: (x, y), 2: (x, y)}` in metres. Player 1 is the near/bottom court half
and player 2 is the far/top court half. `CourtReference.to_court()` performs
the image-pixel to metric homography projection. The current code already
sets metric ball positions to `NaN` outside court-visible frames and detects
hits/bounces from the smoothed trajectory. Camera cuts are represented by
contiguous court-visible segments; tactical velocities and targets never span
those segments.

## Positional advantage

Carvalho, Araújo, Travassos, Esteves, Pessanha, Pereira and Davids (2013),
[*Dynamics of players' relative positioning during baseline rallies in
tennis*](https://doi.org/10.1080/02640414.2013.792944), define the individual
positional score:

\[
P(x,y) = (2 d_{cl})^2 + d_n^2,
\]

where `dcl` is the distance to the court center line and `dn` is the distance
to the net. The weighting `2:1` reflects the relation used in that paper
between lateral and longitudinal distances. TennisVision uses metres, so the
score is in m².

For the repository's player convention the signed difference is:

\[
PA = P_{near} - P_{far}.
\]

Following the paper's convention, a negative value means the near player has
the lower geometric score, while a positive value means the far player has
the lower score. This is an index of relative geometry, not a probability of
winning a point. It has no learned calibration and no causal claim about the
next shot.

The implementation uses `abs(x - court_width / 2)` and
`abs(y - net_y)`. Therefore reflecting both players from the left side of the
court to the right side leaves their scores and the PA index unchanged. The
coordinate system is the existing doubles court model: width 10.97 m, length
23.77 m, and net at `y = 11.885 m`.

## Movement features

For each player and frame the tactical extractor reports:

- metric position `(x_m, y_m)`,
- causal velocity `(vx_m_s, vy_m_s)`,
- speed in m/s and km/h,
- direction `atan2(vy, vx)` in radians and degrees.

Velocity is a backward finite difference over the configurable
`--tactical-velocity-window` interval. It is only emitted when the complete
interval has finite positions, belongs to one court-visible segment, and has
strictly increasing timestamps. A zero velocity has speed zero and an
undefined direction (`NaN`). Missing values are not replaced with zero in the
CSV; the explicit validity columns distinguish missing from stationary.

## Reachability

The simple baseline is:

\[
T_{reach,base} = \frac{\|p - q\|}{v_{max}},
\]

where `p` is the current player position, `q` is a target position in metres,
and `vmax` is the configurable `--tactical-max-speed` value. The default
8.0 m/s is a transparent heuristic, not a validated physical constant.

The dynamic baseline uses the current velocity. Its component toward the
target is used as the initial speed in a constant-acceleration-to-a-cap
calculation. A configurable `--tactical-direction-penalty` is added only
when the current velocity points away from the target. The acceleration,
speed cap and penalty are all explicit in `ReachabilityConfig`; they should be
calibrated against data before being interpreted physically.

If velocity is unavailable, the extractor falls back to the distance/max-speed
baseline and records `reachability_model=baseline`. If position or target is
missing, reachability fields remain empty and `reachability_valid=0`.

The current integration derives optional targets only from detected bounce
events. A bounce is the reliable ground-contact case for a planar homography;
an airborne ball projection is never treated as an interception point. Since
the next bounce is known only after offline event processing, these rows are
labelled `detected_bounce_retrospective` and are explicitly retrospective
diagnostics, not real-time predictors available at the hit frame. If no
reliable bounce target exists, the reachability fields are missing rather than
invented.

The margin is:

\[
reachability\_margin = time\_available - T_{reach}.
\]

Positive values indicate that the configured model estimates enough available
time. This interpretation is conditional on the heuristic model and target
quality; it is not a classification probability.

## CSV schema

Run:

```bash
python main.py \
    --video input/match.mp4 \
    --ball-model models/ball_yolo26s.pt \
    --court-model models/court_pose_yolo26.pt \
    --tactical-analysis \
    --tactical-export output/tactical.csv
```

`--tactical-export` also enables the analysis automatically. Relevant
configuration flags are:

```text
--tactical-velocity-window SECONDS   backward velocity interval (default 0.5)
--tactical-max-speed M_PER_S         baseline/dynamic speed cap (default 8.0)
--tactical-acceleration M_PER_S2     dynamic acceleration heuristic (default 4.0)
--tactical-direction-penalty SECONDS penalty for moving away (default 0.25)
```

The CSV has one row per frame/player and contains the video identifier, frame
and timestamp, segment id, metric coordinates, validity flags, velocity and
direction, individual Carvalho score, signed PA index, target and target
source, baseline/dynamic/chosen reach times, available time and reachability
margin. It also records `position_source` (`detected`, `interpolated`,
`missing`, or `unspecified` when no box provenance was supplied),
`player_detection_confidence` (empty for interpolated or missing positions),
`court_fit_keypoints`, `court_ransac_inliers`, and `court_inlier_rmse_m`.
An absent court fit has zero keypoints/inliers and an empty RMSE; when court
metadata is not supplied, all three diagnostics are empty. The counts refer
to the temporally smoothed keypoints used for fitting. RMSE is computed in
metres on the fit's RANSAC inliers under the final homography, including any
optional line refinement. It is an in-sample diagnostic, not an independent
estimate of player-position accuracy. Numeric missing values are empty CSV
fields; no pixel coordinates and no invented probabilities are exported.
Units are encoded in column names.

Without `--tactical-analysis` and `--tactical-export`, the existing pipeline
does not execute this stage and its default behaviour remains unchanged.

## Assumptions and limitations

The positional score is a geometric baseline developed for relative
positioning, not a model of shot quality or point outcome. Player 1/2 labels
are near/far court-half labels and may be re-established after a camera cut by
the existing tracker selection. Homography errors, foot-point errors,
occlusion, and event-detection errors propagate to tactical features.

The reachability model does not represent reaction time, stroke preparation,
body orientation, acceleration limits measured for a specific athlete,
obstacles, or the ball's 3-D flight. The default constants are starting
heuristics. A future validation study should estimate them from labelled
tracking data and report uncertainty.

## Reproducibility

The numerical tests use only synthetic NumPy arrays and do not load YOLO
weights, GPU resources, or video files:

```bash
python -m unittest discover -s tests -v
```

The next iteration should build a labelled event dataset and compare
calibrated probabilistic models for winning-shot or point-outcome estimates.
That work is intentionally outside this first geometric/dynamic baseline.
