import csv
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tennisvision.geometry import (COURT_MODEL_POINTS, COURT_WIDTH_DOUBLES,
                                   NET_Y, CourtReference)
from tennisvision.detect.players import PlayerTracker
from tennisvision.tactics import (
    ReachabilityConfig,
    carvalho_pa_index,
    carvalho_position_score,
    export_tactical_csv,
    extract_tactical_features,
    time_to_reach_baseline,
    time_to_reach_dynamic,
)


class TacticalNumericsTests(unittest.TestCase):
    def test_position_score_and_pa_are_left_right_symmetric(self):
        near = np.array([2.0, 20.0])
        far = np.array([8.0, 3.0])
        reflected_near = np.array([COURT_WIDTH_DOUBLES - near[0], near[1]])
        reflected_far = np.array([COURT_WIDTH_DOUBLES - far[0], far[1]])

        self.assertAlmostEqual(
            carvalho_position_score([COURT_WIDTH_DOUBLES / 2 + 1, NET_Y + 2]),
            8.0,
        )
        self.assertAlmostEqual(
            carvalho_pa_index(near, far),
            carvalho_pa_index(reflected_near, reflected_far),
        )

    def test_reachability_distance_is_in_metres(self):
        self.assertAlmostEqual(
            time_to_reach_baseline([1.0, 2.0], [4.0, 6.0], 5.0),
            1.0,
        )

    def test_dynamic_reachability_distinguishes_toward_and_away_motion(self):
        config = ReachabilityConfig(
            max_speed_m_s=8.0,
            acceleration_m_s2=4.0,
            direction_change_penalty_s=0.5,
        )
        baseline = time_to_reach_baseline([0.0, 0.0], [8.0, 0.0], 8.0)
        toward = time_to_reach_dynamic(
            [0.0, 0.0], [3.0, 0.0], [8.0, 0.0], config)
        away = time_to_reach_dynamic(
            [0.0, 0.0], [-3.0, 0.0], [8.0, 0.0], config)
        # The max-speed baseline is an ideal upper-speed bound; a bounded
        # acceleration model may take longer even when the player is already
        # moving toward the target.
        self.assertGreater(toward, baseline)
        self.assertGreater(away, toward)

    def test_missing_and_anomalous_inputs_return_missing(self):
        self.assertTrue(np.isnan(time_to_reach_baseline([np.nan, 0], [1, 1])))
        self.assertTrue(np.isnan(time_to_reach_dynamic(
            [0, 0], [np.nan, 0], [1, 1])))
        self.assertTrue(np.isnan(time_to_reach_baseline([0, 0], [1, 1], 0)))

    def test_stationary_player_has_zero_speed_and_no_direction(self):
        players = [{1: [2.0, 20.0], 2: [8.0, 3.0]} for _ in range(6)]
        features = extract_tactical_features(
            players, 10.0, velocity_window_s=0.2)
        self.assertTrue(np.allclose(features.speeds_m_s[2:, 0], 0.0))
        self.assertTrue(np.isnan(features.directions_rad[2:, 0]).all())

    def test_nonmonotonic_timestamps_do_not_create_velocity(self):
        players = [{1: [float(i), 20.0], 2: [8.0, 3.0]} for i in range(5)]
        timestamps = np.array([0.0, 0.1, 0.1, 0.3, 0.4])
        features = extract_tactical_features(
            players, 10.0, timestamps_s=timestamps, velocity_window_s=0.2)
        self.assertTrue(np.isnan(features.velocities_m_s[2, 0]).all())
        self.assertTrue(np.isnan(features.velocities_m_s[3, 0]).all())

    def test_camera_segment_break_is_not_bridged(self):
        players = [
            {1: [0.0, 20.0], 2: [8.0, 3.0]},
            {1: [1.0, 20.0], 2: [8.0, 3.0]},
            {},
            {1: [100.0, 20.0], 2: [8.0, 3.0]},
            {1: [101.0, 20.0], 2: [8.0, 3.0]},
        ]
        features = extract_tactical_features(
            players, 10.0, segment_ids=np.array([0, 0, -1, 1, 1]),
            velocity_window_s=0.1)
        self.assertTrue(np.isnan(features.velocities_m_s[3, 0]).all())
        self.assertEqual(features.segment_id[3], 1)

    def test_reachability_uses_ground_bounce_target_only(self):
        players = [
            {1: [5.0, 20.0], 2: [5.0, 3.0]},
            {1: [5.0, 20.0], 2: [5.0, 3.0]},
            {1: [5.0, 20.0], 2: [5.0, 3.0]},
            {1: [5.0, 20.0], 2: [5.0, 3.0]},
        ]
        ball_court = np.array([
            [5.0, 10.0],  # airborne projection is not used as a target
            [5.0, 9.0],
            [5.0, 8.0],
            [5.0, 20.0],  # reliable ground-contact target
        ])
        features = extract_tactical_features(
            players, 10.0, segment_ids=np.zeros(4, dtype=int),
            ball_court=ball_court, bounces=[3], velocity_window_s=0.1)
        self.assertTrue(features.target_valid[0, 0])
        np.testing.assert_allclose(features.target_positions_m[0, 0], [5.0, 20.0])
        self.assertAlmostEqual(features.time_available_s[0, 0], 0.3)
        self.assertFalse(features.target_valid[0, 1])

    def test_export_units_and_missing_values(self):
        players = [{1: [2.0, 20.0], 2: [8.0, 3.0]}, {}]
        features = extract_tactical_features(players, 10.0)
        with tempfile.TemporaryDirectory() as directory:
            path = export_tactical_csv(
                features, Path(directory) / "tactical.csv", video_id="match.mp4")
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["video_id"], "match.mp4")
        self.assertEqual(rows[0]["x_m"], "2.0")
        self.assertEqual(rows[0]["speed_kmh"], "")
        self.assertEqual(rows[2]["position_valid"], "0")
        self.assertEqual(rows[2]["x_m"], "")

    def test_export_distinguishes_detected_interpolated_and_missing_positions(self):
        boxes = [
            {1: np.array([0, 0, 10, 20, 0.9])},
            {},
            {1: np.array([20, 0, 30, 20, 0.8])},
        ]
        PlayerTracker._interpolate_player_gaps(boxes, max_gap=1)
        self.assertTrue(np.isnan(boxes[1][1][4]))
        players = [{1: [2.0 + i, 20.0]} for i in range(3)]
        pixels = COURT_MODEL_POINTS[:4] * [100.0, 30.0] + [20.0, 40.0]
        court = CourtReference.from_keypoints(pixels)
        features = extract_tactical_features(
            players, 10.0, player_boxes=boxes, courts=[court, court, None])
        with tempfile.TemporaryDirectory() as directory:
            path = export_tactical_csv(features, Path(directory) / "quality.csv")
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["position_source"], "detected")
        self.assertEqual(rows[0]["player_detection_confidence"], "0.9")
        self.assertEqual(rows[2]["position_source"], "interpolated")
        self.assertEqual(rows[2]["player_detection_confidence"], "")
        self.assertEqual(rows[1]["position_source"], "missing")
        self.assertEqual(rows[0]["court_fit_keypoints"], "4")
        self.assertEqual(rows[0]["court_ransac_inliers"], "4")
        self.assertLess(float(rows[0]["court_inlier_rmse_m"]), 1e-6)
        self.assertEqual(rows[4]["court_fit_keypoints"], "0")
        self.assertEqual(rows[4]["court_inlier_rmse_m"], "")

    def test_cli_defaults_remain_compatible_and_flags_parse(self):
        from main import parse_args

        base = ["main.py", "--video", "v.mp4", "--ball-model", "b.pt",
                "--court-model", "c.pt"]
        with patch.object(sys, "argv", base):
            args = parse_args()
        self.assertFalse(args.tactical_analysis)
        self.assertIsNone(args.tactical_export)

        with patch.object(sys, "argv", base + [
                "--tactical-analysis", "--tactical-export", "out.csv"]):
            args = parse_args()
        self.assertTrue(args.tactical_analysis)
        self.assertEqual(args.tactical_export, "out.csv")

    def test_cli_exports_decoded_frames_when_container_count_differs(self):
        import main

        frame_count = 3
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        court_pixels = COURT_MODEL_POINTS * 18 + [100, 20]
        player_boxes = {10: [185, 380, 195, 420, 0.9],
                        20: [185, 10, 195, 40, 0.9]}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            csv_path = path / "tactical.csv"
            args = ["main.py", "--video", "v.mp4", "--ball-model", "b.pt",
                    "--court-model", "c.pt", "--cache", directory,
                    "--output", str(path / "annotated.mp4"),
                    "--tactical-export", str(csv_path)]
            players_cache = path / "players_v2_imgsz1280.pkl"
            players_cache.write_bytes(pickle.dumps([{}] * 5))

            with (patch.object(sys, "argv", args),
                  patch.object(main, "VideoReader") as reader,
                  patch.object(main, "CourtKeypointDetector") as court,
                  patch.object(main, "PlayerTracker") as tracker,
                  patch.object(main, "BallDetector") as ball,
                  patch.object(main, "VideoWriter") as writer):
                video = reader.return_value
                video.n_frames, video.fps = 5, 25.0
                video.width, video.height = 640, 480
                video.frames.side_effect = lambda: iter([frame.copy()] * frame_count)
                court.return_value.detect_frames.return_value = np.repeat(
                    court_pixels[None], frame_count, axis=0)
                tracker.return_value.track_frames.return_value = [player_boxes] * frame_count
                tracker.return_value.select_players.side_effect = PlayerTracker.select_players
                ball.return_value.detect_frames.return_value = np.full((frame_count, 3), np.nan)

                main.main()

            self.assertEqual(writer.return_value.__enter__.return_value.write.call_count,
                             frame_count)
            self.assertEqual(len(pickle.loads(players_cache.read_bytes())), frame_count)
            with csv_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["frame_index"]) for row in rows], [0, 0, 1, 1, 2, 2])
            self.assertTrue(all(row["positional_advantage_index_m2"] for row in rows))


if __name__ == "__main__":
    unittest.main()
