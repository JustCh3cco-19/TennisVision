"""Fine-Tennis10 stroke classification from tracked H36M 3D poses."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def prepare_skeleton(sequence, frames):
    sequence = np.asarray(sequence, dtype=np.float32)
    if (sequence.ndim != 3 or sequence.shape[1:] != (17, 3)
            or not len(sequence) or not np.isfinite(sequence).all()):
        raise ValueError("Expected finite H36M skeleton coordinates of shape (T, 17, 3)")
    indices = np.linspace(0, len(sequence) - 1, frames).round().astype(int)
    return torch.from_numpy(sequence[indices].reshape(-1))


class Classifier(nn.Module):
    def __init__(self, in_features, classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, classes),
        )

    def forward(self, sequence):
        return self.net(sequence)


@torch.inference_mode()
def classify_shots(shots, fps, n_frames, checkpoint_path, tracks_path):
    """Attach a stroke class when the striker has a continuous pose window."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    frames = checkpoint["frames"]
    model = Classifier(frames * 17 * 3, len(labels))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tracks = json.loads(Path(tracks_path).read_text(encoding="utf-8"))
    for player, track in tracks.items():
        if player not in {"1", "2"} or not isinstance(track, list) or len(track) != n_frames:
            raise ValueError("Each pose track must be indexed by player (1 or 2) "
                             "and contain one entry per video frame")
    radius = max(1, round(0.8 * fps))
    classified = 0
    for shot in shots:
        track = tracks.get(str(shot.player))
        if track is None:
            continue
        start, end = shot.frame - radius, shot.frame + radius + 1
        if start < 0 or end > n_frames:
            continue
        clip = track[start:end]
        if any(pose is None for pose in clip):
            continue
        inputs = prepare_skeleton(clip, frames)
        shot.stroke_class = labels[int(model(inputs.unsqueeze(0)).argmax(dim=1).item())]
        classified += 1
    return classified
