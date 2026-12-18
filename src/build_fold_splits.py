"""Pre-compute and lock `contracts/fold_splits.json` (StratifiedGroupKFold 5-fold, seed 42)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "trainGPU_v2.csv", usecols=["video_id", "is_jumpscare_onset"])
    per_vid = df.groupby("video_id")["is_jumpscare_onset"].sum().sort_index()
    vids = per_vid.index.to_numpy()
    y = (per_vid.to_numpy() > 0).astype(int)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for k, (tr, va) in enumerate(sgkf.split(vids, y, groups=vids)):
        folds.append(
            {
                "fold": k,
                "train_video_ids": vids[tr].tolist(),
                "val_video_ids": vids[va].tolist(),
                "val_n_videos": int(len(va)),
                "val_n_videos_with_js": int(y[va].sum()),
                "val_n_zero_js_videos": int(len(va) - y[va].sum()),
                "val_n_onsets": int(per_vid.to_numpy()[va].sum()),
            }
        )
    out = {
        "schema": "snapguard-fold-splits/v1",
        "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "stratify_by": "video has >=1 is_jumpscare_onset",
        "n_videos": int(len(vids)),
        "folds": folds,
    }
    path = root / "contracts" / "fold_splits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for f in folds:
        print(f["fold"], f["val_n_videos"], f["val_n_videos_with_js"], f["val_n_onsets"])


if __name__ == "__main__":
    main()
