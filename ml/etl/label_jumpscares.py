"""
Step 2: Native Audio+Video Multimodal Jumpscare Labeler (Gemini Flash API).

Reads 10s candidate clips from `candidates_meta.json`, sends each clip to Gemini Flash
using strict Structured JSON output with the 4 Jump Scare criteria + 4 Exclusion rules,
supports checkpoint/resume, exponential backoff, optional Zero-Storage `--cleanup-clips`,
and exports:
  1) `data/labels_ai_250.json` (snapguard-labels/v3 compatible + evidence)
  2) `data/train_dataset_250.csv` (18D features + +-1.0s binary labels)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SYSTEM_PROMPT = """당신은 서양 공포 단편 영화 데이터셋의 '점프스케어(Jump Scare)' 구간을 정밀하게 판별하는 멀티모달 영상·오디오 전문 심사관입니다.
제공된 10초 클립의 비디오 화면과 오디오 트랙을 동시에 분석하여 아래 [점프스케어 판별 기준]과 [제외 규칙]을 엄격히 적용하십시오.

### [점프스케어 판별 기준 - 아래 4가지를 모두 충족해야 함]
1. 청각적 급변: 직전 1~3초의 정적이나 일정한 배경음을 깨고, 날카로운 효과음(스팅어), 비명, 괴성, 강한 충격음이 갑자기 터질 것.
2. 시각적 급변 (0.5초 이내): 청각적 급변과 동시에(0.5초 이내) 위협 주체(귀신, 괴물, 인물 등)가 프레임 밖에서 갑자기 들이닥치거나, 클로즈업 컷 전환·점등과 함께 나타날 것.
3. 국소적 기습성: 사건 직전 1~2초 동안 위협이 다가오는 과정이나 공격 예고가 드러나지 않아 관객이 불시에 당할 것. (추격전 중이라도 시선 분산 후 컷 전환으로 덮치면 포함)
4. 맥락 무관 시청각 우선: 본편 서사뿐만 아니라 인서트 컷이나 티저 몽타주라도 위 1~3번의 시청각 충격이 성립하면 포함할 것.

### [제외 규칙 - 아래 중 하나라도 해당하면 무조건 `is_jumpscare: false` 처리]
1. 비생물·환경 연출: 문이 쾅 닫힘, 전구·창문 파손, 사물 추락, 천둥번개 등 공포 주체 없이 사물이나 자연현상만 급변하는 연출.
2. 가짜 놀람 (False Scare): 고양이 등 동물이 튀어나오거나, 친구·가족이 장난으로 놀래키는 등 시청각적 충격은 있으나 실질적인 공포·위협 대상이 아닌 경우.
3. 단일 감각 급변:
   - 청각 단독: 화면의 위협적 변화 없이 비명이나 굉음만 크게 들리는 경우.
   - 시각 단독: 무음 또는 잔잔한 배경음악 속에서 위협 대상이 소리 없이 스윽 나타나거나 컷이 전환되는 경우.
4. 예고된 충돌 및 점진적 공포: 위협 주체가 이미 프레임에 잡혀 달려오는 과정이 1~2초 이상 보인 뒤 부딪히거나, 기괴한 분위기로 서서히 압박감만 주는 연출.

반드시 지정된 JSON 스키마로만 응답하십시오.
- `is_jumpscare`가 `true`일 때는 클립 시작 기준 정확한 발현 시점(`clip_relative_timestamp`, 예: "00:05.20" 및 `clip_relative_sec`)과 `excluded_rule: null`을 반환하십시오.
- `is_jumpscare`가 `false`일 때는 `excluded_rule`에 해당 제외 사유("비생물·환경 연출", "가짜 놀람", "청각 단독", "시각 단독", "예고된 충돌/점진적 공포", "기타 기준 미달")를 명시하십시오."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_jumpscare": {"type": "BOOLEAN"},
        "clip_relative_sec": {"type": "NUMBER"},
        "clip_relative_timestamp": {"type": "STRING"},
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        "excluded_rule": {"type": "STRING", "nullable": True},
        "visual_and_audio_evidence": {"type": "STRING"},
    },
    "required": [
        "is_jumpscare",
        "clip_relative_sec",
        "clip_relative_timestamp",
        "confidence",
        "visual_and_audio_evidence",
    ],
}


def format_hms(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def snap_05s(sec: float) -> float:
    return round(float(sec) * 2.0) / 2.0


def judge_clip_gemini(
    client,
    types_mod,
    model_name: str,
    clip_path: Path,
    cand: Dict[str, object],
    max_retries: int = 5,
) -> Dict[str, object]:
    """Send a 10s MP4 clip natively to Gemini Flash with exponential backoff."""
    clip_bytes = clip_path.read_bytes()
    prompt = (
        f"영상 ID: {cand['video_id']} | 제목: {cand['title']}\n"
        f"이 클립은 원본 영상의 {cand['clip_start_sec']:.2f}초 ~ {cand['clip_end_sec']:.2f}초 구간(길이 {cand['clip_duration_sec']:.2f}초)입니다.\n"
        "클립 내 오디오와 비디오를 동시에 정밀 분석해 [점프스케어 판별 기준] 4가지 충족 여부와 [제외 규칙] 해당 여부를 판정하고 JSON으로 반환하세요."
    )

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types_mod.Part.from_bytes(data=clip_bytes, mime_type="video/mp4"),
                    prompt,
                ],
                config=types_mod.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                    temperature=0.1,
                ),
            )
            parsed = json.loads(resp.text)
            rel_sec = float(parsed.get("clip_relative_sec", 0.0))
            rel_sec = max(0.0, min(float(cand["clip_duration_sec"]), rel_sec))
            orig_sec = round(float(cand["clip_start_sec"]) + rel_sec, 2)
            return {
                "video_id": cand["video_id"],
                "candidate_idx": cand["candidate_idx"],
                "clip_path": str(clip_path),
                "clip_start_sec": float(cand["clip_start_sec"]),
                "is_jumpscare": bool(parsed["is_jumpscare"]),
                "clip_relative_sec": round(rel_sec, 2),
                "clip_relative_timestamp": parsed.get(
                    "clip_relative_timestamp", f"00:{rel_sec:05.2f}"
                ),
                "original_movie_timestamp": format_hms(orig_sec),
                "original_timestamp_sec": orig_sec,
                "snapped_05s_timestamp": snap_05s(orig_sec),
                "confidence": parsed.get("confidence", "medium"),
                "excluded_rule": parsed.get("excluded_rule"),
                "visual_and_audio_evidence": parsed.get("visual_and_audio_evidence", ""),
            }
        except Exception as exc:
            last_err = exc
            wait = min(60.0, 2.0 ** (attempt + 1))
            print(
                f"  [RETRY {attempt+1}/{max_retries}] {clip_path.name}: {exc} (sleep {wait:.1f}s)",
                file=sys.stderr,
            )
            time.sleep(wait)

    raise RuntimeError(f"Gemini API failed for {clip_path.name}: {last_err}")


def build_outputs(
    results: List[Dict[str, object]],
    processed_video_ids: List[str],
    features_dir: Path,
    out_json: Path,
    out_csv: Path,
) -> None:
    """Export snapguard-labels/v3 JSON and combined feature+label training CSV."""
    by_vid: Dict[str, List[Dict[str, object]]] = {v: [] for v in processed_video_ids}
    for r in results:
        if r.get("is_jumpscare"):
            by_vid.setdefault(r["video_id"], []).append(r)

    # Deduplicate positive marks within +-1.5s per video
    dedup_by_vid: Dict[str, List[Dict[str, object]]] = {}
    for vid in sorted(by_vid.keys()):
        marks = sorted(by_vid[vid], key=lambda x: x["snapped_05s_timestamp"])
        kept: List[Dict[str, object]] = []
        for m in marks:
            if kept and abs(m["snapped_05s_timestamp"] - kept[-1]["snapped_05s_timestamp"]) <= 1.5:
                continue
            kept.append(m)
        dedup_by_vid[vid] = kept

    export_json = {
        "schema": "snapguard-labels/v3",
        "dataset": "yt250",
        "reviewer": "ai_multimodal_v2",
        "reviewer_name": "Gemini Flash Multimodal (10s Clip Verification)",
        "videos": [
            {
                "video_id": vid,
                "complete": True,
                "marks": [
                    {
                        "id": f"ai2-{vid}-{i}",
                        "timestamp_sec": m["snapped_05s_timestamp"],
                        "original_timestamp_sec": m["original_timestamp_sec"],
                        "original_movie_timestamp": m.get("original_movie_timestamp")
                        or format_hms(float(m["original_timestamp_sec"])),
                        "label": "jump_scare",
                        "confidence": m["confidence"],
                        "note": m["visual_and_audio_evidence"],
                    }
                    for i, m in enumerate(dedup_by_vid[vid], start=1)
                ],
                "segments": [],
                "none": {"intro": False, "outro": False},
            }
            for vid in sorted(dedup_by_vid.keys())
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(export_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build combined feature + label CSV (+-1.0s window + onset)
    frames = []
    for vid in sorted(dedup_by_vid.keys()):
        fpath = features_dir / f"{vid}.csv"
        if not fpath.exists():
            continue
        fdf = pd.read_csv(fpath)
        ts = fdf["timestamp_sec"].to_numpy(dtype=np.float64)
        events = [m["snapped_05s_timestamp"] for m in dedup_by_vid[vid]]
        if not events:
            fdf["is_jumpscare"] = 0
            fdf["is_jumpscare_onset"] = 0
        else:
            e_arr = np.array(events, dtype=np.float64)
            diffs = np.min(np.abs(ts[:, None] - e_arr[None, :]), axis=1)
            fdf["is_jumpscare"] = (diffs <= 1.0 + 1e-9).astype(np.int32)
            onset = np.zeros(len(ts), dtype=np.int32)
            for et in e_arr:
                idx = int(np.argmin(np.abs(ts - et)))
                if abs(ts[idx] - et) <= 1.0 + 1e-9:
                    onset[idx] = 1
            fdf["is_jumpscare_onset"] = onset
        frames.append(fdf)

    if frames:
        train_df = pd.concat(frames, ignore_index=True)
        train_df.to_csv(out_csv, index=False, encoding="utf-8")
        print(
            f"Saved {out_json} ({sum(len(v) for v in dedup_by_vid.values())} jumpscares) "
            f"and {out_csv} ({len(train_df)} rows, pos_frames={int(train_df['is_jumpscare'].sum())})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2: Label 10s candidate clips using Gemini Flash native audio+video API."
    )
    parser.add_argument("--candidates-meta", type=Path, default=Path("temp_clips/candidates_meta.json"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/ai_v2_checkpoints.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("data/labels_ai_250.json"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/train_dataset_250.csv"))
    parser.add_argument("--model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--rpm-delay", type=float, default=1.0)
    parser.add_argument("--cleanup-clips", action="store_true", help="Delete each temp clip after labeling.")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(
            "[ERROR] GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.\n"
            "Set it in PowerShell first: $env:GEMINI_API_KEY='your_api_key'",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print(
            "[ERROR] google-genai SDK is not installed. Run: pip install google-genai",
            file=sys.stderr,
        )
        sys.exit(1)

    payload = json.loads(args.candidates_meta.read_text(encoding="utf-8"))
    candidates = payload["candidates"]

    # Load existing checkpoints
    done_keys = set()
    results: List[Dict[str, object]] = []
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["video_id"], rec["candidate_idx"])
            done_keys.add(key)
            results.append(rec)
        print(f"Loaded {len(done_keys)} checkpointed clip results.")

    client = genai.Client(api_key=api_key)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for idx, cand in enumerate(candidates, start=1):
        key = (cand["video_id"], cand["candidate_idx"])
        if key in done_keys:
            continue
        clip_path = Path(cand["clip_path"])
        if not clip_path.exists():
            print(f"[WARN] Clip missing: {clip_path}, skipping.", file=sys.stderr)
            continue

        print(f"[{idx}/{len(candidates)}] Judging {clip_path.name}...")
        res = judge_clip_gemini(client, types, args.model, clip_path, cand)
        results.append(res)
        with open(args.checkpoint, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

        status = "JUMPSCARE" if res["is_jumpscare"] else f"FALSE ({res['excluded_rule']})"
        print(f"  -> {status} @ {res['original_timestamp_sec']}s ({res['confidence']})")

        if args.cleanup_clips and clip_path.exists():
            os.remove(clip_path)

        if args.rpm_delay > 0:
            time.sleep(args.rpm_delay)

    processed_vids = sorted({c["video_id"] for c in candidates})
    build_outputs(results, processed_vids, args.features_dir, args.out_json, args.out_csv)


if __name__ == "__main__":
    main()
