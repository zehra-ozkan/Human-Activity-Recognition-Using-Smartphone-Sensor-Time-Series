"""Build normalized deep-learning sequences for all 18 activities.

The full 18-activity outputs of ``preprocess.py --all-activities --full-outputs``
exceed GitHub's file limits and need a lot of memory, because that run also
computes the statistical features and CSV files. LSTM / GRU only need the
sequences, so this script reuses the same preprocessing steps (cleaning,
20 Hz alignment, fixed 1 s stride) and writes only:

    data/processed/all_activities_dl/sequences_{1,2,5,10}s.npz

The participant split is read from ``data/processed/all_activities/splits.json``,
so the sequences use exactly the same 36 / 8 / 7 participants as every other
model. Channel normalization statistics are fit on the training participants
only. The output folder is ignored by git.

Usage (from the project root):
    python src/build_sequences.py
"""

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from activity_selection import load_activity_key  # noqa: E402
from features import CHANNEL_NAMES, fit_sequence_scaler, transform_sequences  # noqa: E402
from preprocess import (  # noqa: E402
    RAW_DIR,
    align_accel_and_gyro_20hz,
    parse_raw_sensor_file,
    segment_into_windows,
)

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "all_activities" / "splits.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "all_activities_dl"
WINDOWS = [1, 2, 5, 10]
STRIDE_SEC = 1.0
MAX_GAP_SEC = 0.5


def main() -> None:
    activities = dict(sorted(load_activity_key(RAW_DIR / "activity_key.txt").items()))
    codes = list(activities)
    code_to_label = {code: i for i, code in enumerate(codes)}
    split_info = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    participants = sorted(
        int(s)
        for key in ("train_participants", "val_participants", "test_participants")
        for s in split_info[key]
    )

    aligned = {}
    for subj in participants:
        accel, _ = parse_raw_sensor_file(RAW_DIR / "accel" / f"data_{subj}_accel_phone.txt", set(codes))
        gyro, _ = parse_raw_sensor_file(RAW_DIR / "gyro" / f"data_{subj}_gyro_phone.txt", set(codes))
        aligned[subj] = {}
        for code in codes:
            if code in accel and code in gyro:
                segments = align_accel_and_gyro_20hz(*accel[code], *gyro[code], max_gap_sec=MAX_GAP_SEC)
                if segments:
                    aligned[subj][code] = segments
    print(f"Aligned {len(participants)} participants, {len(codes)} activities.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "labels.json").write_text(
        json.dumps({"label_to_code": {i: c for c, i in code_to_label.items()},
                    "label_to_activity": {i: activities[c] for c, i in code_to_label.items()}}, indent=2),
        encoding="utf-8",
    )

    for w in WINDOWS:
        d = segment_into_windows(aligned, w, code_to_label, split_info, stride_sec=STRIDE_SEC)
        mean, std = fit_sequence_scaler(d["X_train"])
        out = {k: v for k, v in d.items() if not k.startswith("X_")}
        for split in ("train", "val", "test"):
            out[f"X_{split}"] = transform_sequences(d[f"X_{split}"], mean, std)
        del d
        path = OUTPUT_DIR / f"sequences_{w}s.npz"
        np.savez_compressed(path, **out, channel_names=np.array(CHANNEL_NAMES),
                            scaler_mean=mean, scaler_std=std)
        print(f"{w:>2}s  train {out['X_train'].shape}  val {out['X_val'].shape}  "
              f"test {out['X_test'].shape}  -> {path.relative_to(PROJECT_ROOT)}")
        del out


if __name__ == "__main__":
    main()
