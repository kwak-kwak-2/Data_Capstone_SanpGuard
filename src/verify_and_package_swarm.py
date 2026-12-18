"""Verify the GPU swarm package integrity, audit legacy rules, and build `snapguard_gpu_swarm.zip`."""

from __future__ import annotations

import argparse
import json
import py_compile
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import TARGETS  # noqa: E402

LEGACY = re.compile(
    r"anticipation only|pure anticipation|exclude impact|100% Strict Causal|Zero Leakage|사전 예측|미래 프레임.{0,20}금지",
    re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GPU swarm package integrity.")
    parser.add_argument("--check-only", action="store_true", help="Run checks without building zip.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    rows = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, "PASS" if ok else "FAIL", detail))

    df = pd.read_csv(root / "data" / "trainGPU_v2.csv")
    check("shape (284081, 48)", df.shape == (284081, 48), str(df.shape))
    check("last 4 cols == targets", list(df.columns[-4:]) == TARGETS, str(list(df.columns[-4:])))
    num = df.drop(columns=["video_id"]).to_numpy(dtype=np.float64)
    check("0 NaN / 0 Inf", int(df.isna().sum().sum()) == 0 and int(np.isinf(num).sum()) == 0)

    wl = json.loads((root / "contracts" / "feature_whitelist.json").read_text(encoding="utf-8"))
    union = wl["audio_cols"] + wl["video_cols"] + wl["cross_meta_cols"]
    inputs = list(df.columns[2:-4])
    check("whitelist == 42 input cols (no overlap)", sorted(union) == sorted(inputs) and len(set(union)) == len(union) == 42, f"{len(union)} cols")
    check("forbidden_target_cols == targets", wl["forbidden_target_cols"] == TARGETS)
    check("log1p cols subset of inputs", set(wl["log1p_skew_cols"]) <= set(inputs))

    fs = json.loads((root / "contracts" / "fold_splits.json").read_text(encoding="utf-8"))
    val_all = [v for f in fs["folds"] for v in f["val_video_ids"]]
    check("folds cover 250 videos, disjoint", len(val_all) == len(set(val_all)) == 250 == df["video_id"].nunique() and set(val_all) == set(df["video_id"]))
    ratios = [f["val_n_videos_with_js"] / f["val_n_videos"] for f in fs["folds"]]
    check("balanced JS-video ratio per fold", max(ratios) - min(ratios) <= 0.10, " ".join(f"{r:.2f}" for r in ratios))
    check("train/val disjoint per fold", all(not set(f["train_video_ids"]) & set(f["val_video_ids"]) for f in fs["folds"]))

    ok_compile = True
    for p in sorted((root / "src").glob("*.py")):
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            ok_compile = False
            print(exc)
    check("py_compile src/*.py", ok_compile)

    audit_files = [root / "agent.md", root / "README.md", root / "SWARM_CONTRACT.md", root / "GPU_SWARM_START_PROMPT.txt",
                   root / "docs" / "MODELING_MASTER_PLAN.md"] + sorted((root / "agents").glob("*.md"))
    hits = []
    for p in audit_files:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if LEGACY.search(line):
                hits.append(f"{p.name}:{i}")
    check("legacy-rule grep (docs)", not hits, ", ".join(hits))
    stale = [p.name for p in sorted((root / "src").glob("*.py")) if "trainGPU.csv" in p.read_text(encoding="utf-8") and p.name not in ("build_meta_desync_features.py", "verify_and_package_swarm.py")]
    check("src references only trainGPU_v2", not stale, ", ".join(stale))

    for r in rows:
        print(f"{r[1]:4s} | {r[0]} | {r[2]}")
    if any(r[1] == "FAIL" for r in rows):
        raise SystemExit("Verification failed; package not built.")
    if args.check_only:
        return

    include = [root / "SWARM_CONTRACT.md", root / "GPU_SWARM_START_PROMPT.txt", root / "requirements_gpu.txt", root / "README.md", root / "agent.md",
               root / "data" / "trainGPU_v2.csv", root / "data" / "labels_ai_250.json", root / "data" / "meta_summation.csv"]
    include += sorted((root / "agents").glob("*.md")) + sorted((root / "contracts").glob("*"))
    include += sorted((root / "docs").glob("*.md")) + sorted((root / "src").glob("*.py"))
    zpath = root / "snapguard_gpu_swarm.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in include:
            zf.write(p, arcname=p.relative_to(root).as_posix())
    print(f"ZIP {zpath.name} {zpath.stat().st_size/1024/1024:.2f} MB, {len(include)} files")
    with zipfile.ZipFile(zpath) as zf:
        for i in zf.infolist():
            print(f"  {i.filename:50s} {i.file_size/1024/1024:8.3f} MB")


if __name__ == "__main__":
    main()

