#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    echo 'Usage: training/train_all.sh [ball] [court] [fine]'
    echo 'With no arguments, train all three in order.'
    echo 'Environment: PYTHON_BIN, BALL_MODEL, COURT_MODEL, BALL_EPOCHS, COURT_EPOCHS, FINE_EPOCHS'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# == 0 )); then
    set -- ball court fine
fi
for stage in "$@"; do
    case "$stage" in
        ball|court|fine) ;;
        *) usage >&2; exit 2 ;;
    esac
done

python_bin=${PYTHON_BIN:-"$PWD/.venv/bin/python"}
court_source=datasets/court-kps/data
court_out=datasets/court-pose
ball_yaml=datasets/ball/training.yaml

for stage in "$@"; do
    echo "== $stage =="
    case "$stage" in
        ball)
            "$python_bin" - "$ball_yaml" <<'PY'
import json
import sys
from pathlib import Path

target = Path(sys.argv[1])
root = target.parent.resolve()
splits = {"train": "train", "val": "valid", "test": "test"}
for directory in splits.values():
    for kind in ("images", "labels"):
        if not (root / directory / kind).is_dir():
            raise SystemExit(f"Missing dataset directory: {root / directory / kind}")
target.write_text(
    f"path: {json.dumps(str(root))}\n"
    + "".join(f"{key}: {value}/images\n" for key, value in splits.items())
    + "names: ['tennis ball']\n",
    encoding="utf-8",
)
PY
            "$python_bin" training/train_ball.py --data "$ball_yaml" \
                --model "${BALL_MODEL:-yolo26n.pt}" --epochs "${BALL_EPOCHS:-100}" \
                --batch "${BALL_BATCH:-4}"
            ;;
        court)
            if [[ ! -f "$court_out/court-pose.yaml" ]]; then
                "$python_bin" training/prepare_court_pose_dataset.py \
                    --data-json "$court_source/data_train.json" \
                    --val-json "$court_source/data_val.json" \
                    --images-dir "$court_source/images" --out "$court_out"
            fi
            "$python_bin" training/train_court_pose.py --data "$court_out/court-pose.yaml" \
                --model "${COURT_MODEL:-yolo26n-pose.pt}" --epochs "${COURT_EPOCHS:-80}" \
                --batch "${COURT_BATCH:-4}"
            ;;
        fine)
            "$python_bin" -m training.train_fine_tennis10 \
                --epochs "${FINE_EPOCHS:-60}" --batch "${FINE_BATCH:-128}"
            ;;
    esac
done
