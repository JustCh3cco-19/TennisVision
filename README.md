# TennisVision - Tennis Match Analysis with YOLO26

[![Download Paper](https://img.shields.io/badge/Download-Paper_PDF-blue?logo=github)](https://github.com/JustCh3cco-19/TennisVision/releases/latest/download/TennisVisionPaper.pdf)

Analyzes broadcast tennis videos: detects the two players and the ball,
reconstructs the court geometry, and computes shot speed, shot count,
shot type and player movement speed, rendered on an annotated video
(detection confidences, fading ball trail, top-down minimap with bounce
marks, per-player stats panel, court model overlay reprojected through the
fitted homography with RANSAC inliers/outliers highlighted).

## Pipeline

video -> court keypoints (YOLO26-pose) -> per-frame homography -> player tracking
(YOLO26) -> ball detection (YOLO26 fine-tuned) -> off-court + static-hotspot
rejection -> piecewise parabolic smoothing -> projection to metric court space
-> shot + bounce detection -> shot classification (serve/volley/groundstroke)
-> statistics -> rendering.

An optional detector-free tactical stage can consume the same metric player
tracks and detected ground bounces to compute an interpretable positional
advantage index, velocity/direction features, and a heuristic reachability
estimate. It is enabled with `--tactical-analysis`; add
`--tactical-export output/tactical.csv` to write the structured results. The
default pipeline is unchanged when these flags are omitted. See
[`docs/tactical_analysis.md`](docs/tactical_analysis.md) for the formulas,
units, validity flags and limitations.

## Repository structure

```text
main.py                  entry point: full analysis pipeline on a video
tennisvision/            library code
    detect/              YOLO wrappers: ball, court keypoints, player tracking
    geometry.py          court reference + homography (pixel <-> metric court)
    smoothing.py         ball trajectory smoothing (piecewise parabolic fit)
    events.py            shot/hit and bounce detection
    analytics.py         shot classification, shot and movement statistics
    tactics/             positional advantage, reachability and CSV export
    viz.py               frame annotations, stats panel and top-down minimap
    video.py             video I/O
training/                training and dataset-preparation scripts
    train_ball.py        fine-tune YOLO26 on the ball dataset
    train_court_pose.py  train YOLO26-pose on court keypoints
    train_fine_tennis10.py  classify strokes from Fine-Tennis10 3D skeletons
    prepare_court_pose_dataset.py  convert the court keypoint JSON dataset to Ultralytics pose format
models/                  weights (gitignored)
    court_pose_yolo26.pt       court keypoint model (best, trained on Colab)
    court_pose_yolo26_last.pt  last checkpoint (for resuming training)
    ball_yolo26n.pt / ball_yolo26s.pt  fine-tuned ball detectors
    yolo26n.pt / yolo26s.pt    pretrained base weights
    yolo26x.pt                 pretrained weights for player tracking
datasets/                datasets (gitignored)
    ball/                ball detection dataset used by train_ball.py
    ball-full/           superset of ball/ (original full export)
    court-kps/           large court keypoint dataset (used for the Colab training)
    archives/            original .zip archives
    Fine-Tennis10/        skeleton, mesh and ball modalities for stroke recognition
input/                   input videos (gitignored)
output/                  annotated videos and previews (gitignored)
runs/                    Ultralytics training/validation runs (gitignored)
docs/                    report and presentation material
    paper/               LaTeX report
        Makefile         `make` builds diagram + report, `make clean` removes intermediates
        src/             LaTeX sources: report .tex, references.bib
            figures/     report figures (TikZ pipeline diagram + training-curve PNGs)
        TennisVisionPaper.pdf  compiled report PDF (gitignored, generated automatically)
    presentation/        presentation slides
```

## Install

Use a Python version supported by your local PyTorch CUDA setup, for example Python 3.12.

```bash
uv venv --python 3.12 .venv
uv sync --dev
source .venv/bin/activate
uv lock --check
```

The `pyproject.toml` includes the YOLO26 runtime/training stack, OpenCV court
processing, NumPy/SciPy geometry, Pillow rendering and a development group
with the pytest test runner. `uv.lock` pins the complete resolved environment.
The repository tests can be run with either:

```bash
uv run python -m unittest discover -s tests -v
uv run pytest -q
```

## Usage

```bash
python main.py --video input/match.mp4 \
    --ball-model models/ball_yolo26s.pt \
    --court-model models/court_pose_yolo26.pt \
    --output output/annotated.mp4 \
    --cache .cache
```

The terminal reports the six pipeline stages and shows frame progress,
percentage, elapsed time and ETA for long-running operations. Cache hits and
misses are printed explicitly, so it is clear whether a detector is running or
loading saved results.

The annotated output overlays the canonical court model reprojected through
the fitted per-frame homography: when the homography is correct, the projected
lines coincide with the real court lines. Detected court keypoints are colored
by RANSAC status (green inliers kept for the fit, red outliers rejected),
making the robustness of the homography estimation directly verifiable by eye.

Court keypoints are stabilized with a centered temporal median before fitting
one homography per visible frame. This follows broadcast-camera pans and zooms
without reintroducing detector jitter. `--court-smooth-window` controls the
window size (default `11` frames), while `--court-min-keypoints` rejects
close-ups and replay frames with only a few accidental keypoint detections.

Player detections are assigned independently to the near and far court halves,
so tracker ID changes do not drop a player for the rest of a rally. Short
bounded gaps are interpolated; configure the limit with `--player-max-gap`
(default `15` frames). On difficult grass/clay footage,
`--player-court-crops` reruns detection only on a court half where the
full-frame pass found no baseline player. It improves recall but costs extra
inference time. Ball inference defaults to `--ball-imgsz 1280`, which retains
more detail for the few-pixel ball on grass and clay; before smoothing,
off-court detections and static hotspots (a fixed false "ball" from on-screen
graphics or the fence, common on hardcourt) are rejected automatically so they
cannot break a real trajectory near impact. For the court itself,
`--court-preprocess` CLAHE-normalizes each frame before keypoint detection, and
`--court-refine` snaps the projected court lines onto the detected white lines
(chamfer ICP) to correct residual overlay drift. These mitigations improve
short detection failures, but long surface-specific gaps still require
fine-tuning with representative grass/clay footage.

`--ransac-thresh` sets the RANSAC reprojection threshold for the court
homography, in court meters (default `0.4`). Lower it to reject more keypoints
(stricter fit), raise it to tolerate noisier keypoint detections:

```bash
python main.py --video input/match.mp4 \
    --ball-model models/ball_yolo26s.pt \
    --court-model models/court_pose_yolo26.pt \
    --ransac-thresh 0.5
```

## Fine-Tennis10 stroke labels in video inference

Pass the trained classifier and precomputed 3D player tracks to the video pipeline.

```bash
python main.py --video input/match.mp4 \
    --ball-model models/ball_yolo26s.pt \
    --court-model models/court_pose_yolo26.pt \
    --stroke-model runs/fine-tennis10/best.pt \
    --stroke-poses input/match-pose3d.json
```

The pose JSON maps player IDs `"1"` (near side) and `"2"` (far side)
to arrays indexed by the original video frame, starting at frame zero.
Each array has one entry per video frame. An entry contains 17 H36M
joints as XYZ triples in the Fine-Tennis10 coordinate convention, or
`null` for a missing pose. Produce these tracks with an external 3D pose
estimator and align the player IDs with the court halves used by TennisVision.

The classifier uses 0.8 seconds on either side of the detected impact.
The terminal and stats panel show the predicted stroke class when the
striker has poses throughout that window. Shots with incomplete windows
display their geometric type.

## Local Dataset

The ball dataset is local. The extracted training copy is:

```text
datasets/ball/data.yaml
```

A larger, unfiltered export of the same dataset is available at
`datasets/ball-full/data.yaml`. Both YAML files use only local paths.

## Training

Run all three trainings in sequence, or list only the stages you need:

```bash
./training/train_all.sh
./training/train_all.sh ball fine
COURT_EPOCHS=20 COURT_BATCH=4 ./training/train_all.sh court
```

By default the script uses `.venv/bin/python`, YOLO26n for the ball and
YOLO26n-pose for the court. Set `BALL_MODEL` or `COURT_MODEL` to an existing
checkpoint to fine-tune it. The court preparation uses the source train and
validation annotations. Outputs go to `runs/ball`, `runs/court` and
`runs/fine-tennis10`.

```bash
# ball detector, default dataset: datasets/ball/data.yaml
python training/train_ball.py --model models/yolo26n.pt

# equivalent explicit command
python training/train_ball.py --data datasets/ball/data.yaml --model models/yolo26n.pt

# court keypoints: convert the local JSON dataset, then train (done on Colab)
python training/prepare_court_pose_dataset.py --data-json datasets/court-kps/data/data_train.json \
    --images-dir datasets/court-kps/data/images
python training/train_court_pose.py --data <prepared-dataset>/court-pose.yaml

# 10-class stroke recognition using the official Fine-Tennis10 annotations
python training/train_fine_tennis10.py --epochs 60 --batch 128
```
The Fine-Tennis10 trainer reads class IDs from each split's `annotation.txt`.
It reserves 10% of the official training split for checkpoint selection and
evaluates once on the official test split. It uses 3D skeletons as input.
See the [StrokeNet data interface](https://github.com/Madou10-lab/StrokeNet/blob/main/docs/data.md#fine-tennis10) for the pose and ball trajectory benchmark.

For the GTX 1650 4 GB, start with a small batch:

```bash
python training/train_ball.py --model models/yolo26n.pt --batch 4
```
