"""민재가 준 대조용 점수(reference_video_scores.csv)와 이 엔진의 점수를 비교한다.

학습 ETL 과 같은 방식으로 디코딩한다 (480p 이하 스트림, ffmpeg fps=2, 160x90 bilinear / 320x180, 22,050Hz / 16kHz).
영상·소리는 ffmpeg 파이프로 메모리에서만 다루고 파일로 저장하지 않는다. 숫자만 출력한다.

  cd server && SNAPGUARD_M4_FOLDS=0 .venv/bin/python -m snapguard_m4.parity            # 기준 영상 yt_-712lIK9DE8 (fold0 검증 영상)
"""
from __future__ import annotations

import argparse
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from snapguard_server.engine import SessionInfo, Tick

from . import minjae as mj
from .engine import M4Engine
from .precursor import SEMANTIC_COLS


@dataclass
class ParityTick(Tick):
    gray160: Optional[np.ndarray] = None
    bgr320: Optional[np.ndarray] = None
    audio16k: Optional[np.ndarray] = None


def _ff(url_v: str, url_a: str, args, video: bool) -> bytes:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    cmd += ["-i", url_v if video else url_a] + args + ["pipe:1"]
    return subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout


def decode(yt_id: str):
    import yt_dlp

    opts = {"format": "bestvideo[height<=480]+bestaudio/best[height<=480]/best", "quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(f"https://www.youtube.com/watch?v={yt_id}", download=False)
    fmts = info.get("requested_formats") or [info]
    url_v = next(f["url"] for f in fmts if f.get("vcodec") not in (None, "none"))
    url_a = next(f["url"] for f in fmts if f.get("acodec") not in (None, "none"))
    a22 = np.clip(np.frombuffer(_ff(url_v, url_a, ["-vn", "-ac", "1", "-ar", "22050", "-f", "f32le"], False), np.float32).astype(np.float64), -1, 1)
    a16 = np.frombuffer(_ff(url_v, url_a, ["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le"], False), np.float32)
    raw = _ff(url_v, url_a, ["-an", "-vf", "fps=2,scale=160:90:flags=bilinear", "-pix_fmt", "rgb24", "-f", "rawvideo"], True)
    n = len(raw) // (160 * 90 * 3)
    rgb160 = np.frombuffer(raw[: n * 160 * 90 * 3], np.uint8).reshape(n, 90, 160, 3).astype(np.float64)
    gray = (0.299 * rgb160[..., 0] + 0.587 * rgb160[..., 1] + 0.114 * rgb160[..., 2]) / 255.0
    raw = _ff(url_v, url_a, ["-an", "-vf", "fps=2,scale=320:180", "-pix_fmt", "bgr24", "-f", "rawvideo"], True)
    m = len(raw) // (320 * 180 * 3)
    bgr = np.zeros((n, 180, 320, 3), np.uint8)
    bgr[: min(n, m)] = np.frombuffer(raw[: m * 320 * 180 * 3], np.uint8).reshape(m, 180, 320, 3)[:n]
    return float(info.get("duration") or 0.0), a22, a16, gray, bgr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="-712lIK9DE8")
    ap.add_argument("--limit", type=float, default=0.0, help="앞에서부터 이 초까지만 (0 = 전체)")
    a = ap.parse_args()

    t0 = time.time()
    duration, a22, a16, gray, bgr = decode(a.video)
    n = gray.shape[0]
    if a.limit:
        n = min(n, int(a.limit * 2))
    print(f"디코딩 {time.time() - t0:.1f}s · 틱 {n} · 길이 {duration:.1f}s", flush=True)

    eng = M4Engine()
    sess = eng.new_session(SessionInfo(video_id=a.video, duration=duration))
    spf, s16 = 11025, 8000
    a22 = np.pad(a22, (0, max(0, n * spf - len(a22))))
    a16 = np.pad(a16, (0, max(0, n * s16 - len(a16))))
    scores = {}
    t1 = time.time()
    for i in range(n):
        tk = ParityTick(t=i * 0.5, audio=a22[i * spf:(i + 1) * spf].astype(np.float32), sample_rate=22050,
                        frame=bgr[i][..., ::-1].copy(), frame_time=i * 0.5,
                        gray160=gray[i], bgr320=bgr[i], audio16k=a16[i * s16:(i + 1) * s16].astype(np.float32))
        for s in sess.push(tk):
            scores[round(s.t, 1)] = s.score
        if i % 200 == 0:
            print(f"  틱 {i}/{n}  평균 {np.mean(sess.timing_ms):.0f}ms/틱", flush=True)
    ms = np.asarray(sess.timing_ms)
    print(f"처리 {time.time() - t1:.1f}s · 틱당 p50 {np.median(ms):.0f}ms · p95 {np.percentile(ms, 95):.0f}ms")

    ref = pd.read_csv(mj.BUNDLE / "reference_video_scores.csv")
    ref["t"] = ref["timestamp_sec"].round(1)
    ref["ours"] = ref["t"].map(scores)
    both = ref.dropna(subset=["ours"])
    r, o = both["final_stacker_prob"].to_numpy(), both["ours"].to_numpy()
    print(f"비교 틱 {len(both)} · 상관 {np.corrcoef(r, o)[0, 1]:.3f} · 평균 절대 차이 {np.mean(np.abs(r - o)):.4f} · 최대 차이 {np.max(np.abs(r - o)):.3f}")
    print(f"평균 점수 기준 {r.mean():.4f} / 우리 {o.mean():.4f}")
    for name, arr in (("기준", r), ("우리", o)):
        hits = both["t"].to_numpy()[arr >= 0.275]
        print(f"  {name} 0.275 이상 {len(hits)}틱: {', '.join(f'{x:.1f}' for x in hits[:30])}")

    sem = pd.DataFrame(sess.pre.rows)
    sample = mj.BUNDLE / "samples" / f"yt_{a.video}_513d.csv"
    if sample.exists():
        # 민재 학습 CSV 의 같은 영상 값과 단계별 비교 (18D 기본 · 파생 24 · 전조 22)
        from .derived import DERIVED_COLS

        ref_rows = pd.read_csv(sample)
        k = min(len(ref_rows), len(sess.base_rows))
        ours = sess._raw_window(0, k)
        print(f"샘플 CSV 단계별 비교 ({k}틱): 열 | 최대 차이 | 상관")
        for group, cols, mine in (("18D", list(mj.ef.FEATURE_COLUMNS[2:]), ours), ("파생", DERIVED_COLS, ours), ("전조", SEMANTIC_COLS, sem)):
            for c in cols:
                kk = min(k, len(mine))  # 전조 피처는 1틱 늦게 계산해서 마지막 틱이 없다
                x, y = mine[c].to_numpy(float)[:kk], ref_rows[c].to_numpy(float)[:kk]
                cc = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else float("nan")
                print(f"  {group} {c:28s} {np.max(np.abs(x - y)):10.4g} {cc:7.3f}")


if __name__ == "__main__":
    main()
