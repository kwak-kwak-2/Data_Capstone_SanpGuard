"""SnapGuard v2.3 (Track 3-A): Native Fast (hop=320, k=7) Unclipped log1p 50ms + STFT-HPSS Audio Extractor (6D).

Key upgrades over v2.2 (`extract_audio_refined_50ms.py`):
1. Native Fast Kernel (100% Train-Serve identical):
   - 16 kHz mono, causal chunk [max(0, t - 0.5), t] (1.0s causal HPSS buffer [max(0, t - 1.0), t]),
     n_fft=256, hop_length=320 (20 ms, 25 frames per 0.5s), median_filter kernel size 7.
   - Real CPU threads=1 1-step latency <= 1.9 ms (keeps total Hybrid E2E <= 20.0 ms).
2. Smooth unclipped log1p compression (eliminates flat 100.0 ceiling saturation & DL gate collapse):
   - hpss_perc_surge / hpss_harm_hf_surge: eps=1e-6, numerical safety cap 1e4, then np.log1p(max(ratio, 0)).
   - sub50_attack_slope_max / sub50_micro_silence_drop: smooth np.log1p(max(x, 0)).
3. 100% Zero-Storage & Non-Destructive:
   - Audio-only download via yt-dlp into tempfile.TemporaryDirectory() decoded via ffmpeg pipe;
     guaranteed cleanup in `try ... finally`.
   - Outputs ONLY to `new_version/data/audio_refined_50ms_v23_hop320.parquet` (resumable every 5 videos).
   - Never modifies `data/audio_refined_50ms.parquet`.

Usage:
    python new_version/src/extract_audio_refined_v23.py --self-test
    python new_version/src/extract_audio_refined_v23.py --mode full250
    python new_version/src/extract_audio_refined_v23.py --audit-only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import skew as scipy_skew
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_events import benchmark_cpu_latency  # noqa: E402

SR = 16000
STEP_SAMPLES = 8000       # 0.5s at 16 kHz
SUB50_SAMPLES = 800       # 50ms at 16 kHz (10 sub-frames per 0.5s)
BUF_SAMPLES = 16000       # 1.0s strictly causal local STFT-HPSS buffer
N_FFT = 256
HOP_LEN = 320             # 20ms hop -> 25 frames = 0.5s (100% Train-Serve fast kernel)
HPSS_KERNEL = 7           # median_filter size=7
BIN_2KHZ = int(round(2000.0 / (SR / N_FFT)))  # 32
BIN_6KHZ = int(round(6000.0 / (SR / N_FFT)))  # 96
LAST_500MS_FRAMES = 25    # 0.5s / 0.02s
HANN_WIN = np.hanning(N_FFT).astype(np.float32)

AUDIO_REFINED_COLS: Tuple[str, ...] = (
    "sub50_crest_factor",
    "sub50_attack_slope_max",
    "sub50_micro_silence_drop",
    "hpss_perc_surge",
    "hpss_harm_hf_surge",
    "hpss_harm_to_perc_ratio",
)

OUT_PARQUET = PROJECT_ROOT / "data" / "audio_refined_50ms_v23_hop320.parquet"
OLD_PARQUET = PROJECT_ROOT / "data" / "audio_refined_50ms.parquet"
STATUS_DIR = PROJECT_ROOT / "outputs" / "v23_audio"
TRAIN_CSV = PROJECT_ROOT / "data" / "trainGPU_v2.csv"
HITL_CSV = PROJECT_ROOT / "reports" / "hitl_review_top100_labeled.csv"


def compute_1step_raw_features_v23(
    buf_1s: np.ndarray,
    prev_tail_4sub50: np.ndarray,
) -> Tuple[float, float, float, float, float, np.ndarray]:
    """Compute strictly causal 1-step sub-50ms stats + fast STFT-HPSS (hop=320, k=7) raw energies.

    Returns: (crest, log1p_attack_slope_max, log1p_micro_silence_drop, perc_e, harm_hf_e, cur_tail_4sub50)
    """
    buf = np.asarray(buf_1s, dtype=np.float32)
    if len(buf) < STEP_SAMPLES:
        buf_padded = np.zeros(STEP_SAMPLES, dtype=np.float32)
        if len(buf) > 0:
            buf_padded[-len(buf):] = buf
        chunk = buf_padded
    else:
        chunk = buf[-STEP_SAMPLES:]

    # 10 non-overlapping 50ms sub-frames strictly inside [t - 0.5s, t]
    frames10 = chunk.reshape(10, SUB50_SAMPLES)
    sub50_rms = np.sqrt(np.mean(frames10 * frames10, axis=1) + 1e-12).astype(np.float64)
    chunk_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
    crest = float(np.max(np.abs(chunk)) / (chunk_rms + 1e-6))

    prev_last = float(prev_tail_4sub50[-1]) if len(prev_tail_4sub50) > 0 else float(sub50_rms[0])
    diffs = np.diff(sub50_rms, prepend=prev_last)
    raw_attack = float(max(0.0, float(np.max(diffs))))
    attack_slope_max = float(np.log1p(raw_attack))

    # Micro-silence drop: min of 4 sub-frames (200ms) strictly preceding the peak sub-frame
    ext_rms = np.concatenate([np.asarray(prev_tail_4sub50, dtype=np.float64), sub50_rms])  # len 14
    pk = int(np.argmax(sub50_rms))
    pk_ext = pk + 4
    prev_200ms = ext_rms[pk_ext - 4 : pk_ext]
    raw_mdrop = float(np.log1p(max(0.0, float(sub50_rms[pk] / (float(np.min(prev_200ms)) + 1e-5)))))
    micro_drop = float(np.log1p(max(0.0, raw_mdrop)))
    new_tail = sub50_rms[-4:].copy()

    # Fast STFT-Domain HPSS: hop=320 (20ms), median_filter k=7 (strictly causal, NO iSTFT)
    if len(buf) < N_FFT:
        stft_in = np.zeros(N_FFT, dtype=np.float32)
        if len(buf) > 0:
            stft_in[-len(buf):] = buf
    else:
        stft_in = buf

    n_frames = 1 + (len(stft_in) - N_FFT) // HOP_LEN
    strides = (stft_in.strides[0] * HOP_LEN, stft_in.strides[0])
    framed = np.lib.stride_tricks.as_strided(stft_in, shape=(n_frames, N_FFT), strides=strides)
    S = np.abs(np.fft.rfft(framed * HANN_WIN, axis=1)).T.astype(np.float32, copy=False)  # (129, n_frames)

    if S.shape[1] >= 3:
        k_t = min(HPSS_KERNEL, S.shape[1] if S.shape[1] % 2 == 1 else S.shape[1] - 1)
        m_h = median_filter(S, size=(1, max(3, k_t)), mode="nearest")
        m_p = median_filter(S, size=(HPSS_KERNEL, 1), mode="nearest")
        h2 = m_h * m_h
        p2 = m_p * m_p
        denom = h2 + p2 + 1e-12
        H = S * (h2 / denom)
        P = S * (p2 / denom)
    else:
        H, P = S * 0.5, S * 0.5

    n_tail = min(LAST_500MS_FRAMES, S.shape[1])
    P_tail = P[:, -n_tail:]
    H_hf_tail = H[BIN_2KHZ:BIN_6KHZ, -n_tail:]
    perc_e = float(np.mean(P_tail * P_tail))
    harm_hf_e = float(np.mean(H_hf_tail * H_hf_tail))

    return crest, attack_slope_max, micro_drop, perc_e, harm_hf_e, new_tail


def extract_features_from_waveform_v23(wave: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Extract strictly causal 6D v2.3 audio features for every timestamp_sec row of a video."""
    n = len(timestamps)
    out = np.zeros((n, 6), dtype=np.float32)
    if n == 0:
        return out

    perc_arr = np.zeros(n, dtype=np.float64)
    harm_arr = np.zeros(n, dtype=np.float64)
    prev_tail = np.zeros(4, dtype=np.float64)

    for i, t in enumerate(timestamps):
        end_idx = int(round(float(t) * SR))
        if end_idx <= 0 or len(wave) == 0:
            continue
        start_idx = max(0, end_idx - BUF_SAMPLES)
        seg = wave[start_idx : min(end_idx, len(wave))]
        if end_idx > len(wave) and len(seg) < STEP_SAMPLES:
            pad = np.zeros(STEP_SAMPLES, dtype=np.float32)
            if len(seg) > 0:
                pad[: len(seg)] = seg
            seg = pad

        crest, atk, mdrop, pe, he, prev_tail = compute_1step_raw_features_v23(seg, prev_tail)
        out[i, 0] = crest
        out[i, 1] = atk
        out[i, 2] = mdrop
        perc_arr[i] = pe
        harm_arr[i] = he

    # Causal 5.0s (window=10, shift=1) rolling median surges — NO flat 100.0 clip, smooth log1p!
    p_med = (
        pd.Series(perc_arr, dtype=np.float64)
        .shift(1)
        .rolling(window=10, min_periods=1)
        .median()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    h_med = (
        pd.Series(harm_arr, dtype=np.float64)
        .shift(1)
        .rolling(window=10, min_periods=1)
        .median()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    raw_perc_ratio = np.clip(perc_arr / (p_med + 1e-6), 0.0, 1e4)
    raw_harm_ratio = np.clip(harm_arr / (h_med + 1e-6), 0.0, 1e4)
    out[:, 3] = np.log1p(np.maximum(raw_perc_ratio, 0.0)).astype(np.float32)
    out[:, 4] = np.log1p(np.maximum(raw_harm_ratio, 0.0)).astype(np.float32)
    out[:, 5] = (np.log1p(np.maximum(harm_arr, 0.0)) - np.log1p(np.maximum(perc_arr, 0.0))).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def download_and_decode_audio_zero_storage(video_id: str) -> Optional[np.ndarray]:
    """Download audio-only into TemporaryDirectory, decode via ffmpeg pipe to 16kHz float32, delete temp."""
    yt_id = video_id[3:] if video_id.startswith("yt_") else video_id
    url = f"https://www.youtube.com/watch?v={yt_id}"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    tmpdir_obj = tempfile.TemporaryDirectory(prefix="sg_v23_aud_")
    try:
        tmpdir = tmpdir_obj.name
        out_tmpl = str(Path(tmpdir) / f"{yt_id}.%(ext)s")
        cmd_dl = [
            "yt-dlp",
            "-f", "bestaudio[ext=m4a]/bestaudio",
            "--no-playlist",
            "--retries", "3",
            "--quiet",
            "--no-warnings",
            "-o", out_tmpl,
            url,
        ]
        proc = subprocess.run(cmd_dl, capture_output=True, timeout=90, check=False)
        if proc.returncode != 0:
            return None
        files = [p for p in Path(tmpdir).iterdir() if p.is_file() and not p.name.endswith(".part")]
        if not files:
            return None
        aud_file = files[0]

        cmd_ff = [
            ffmpeg_exe,
            "-v", "error",
            "-i", str(aud_file),
            "-vn",
            "-ac", "1",
            "-ar", str(SR),
            "-f", "f32le",
            "pipe:1",
        ]
        ff = subprocess.run(cmd_ff, capture_output=True, timeout=90, check=False)
        if ff.returncode != 0 or len(ff.stdout) == 0:
            return None
        return np.frombuffer(ff.stdout, dtype=np.float32).copy()
    except Exception:
        return None
    finally:
        tmpdir_obj.cleanup()


def run_self_test() -> Dict[str, Any]:
    """Verify 0.000000 future causality & benchmark 1-step CPU threads=1 latency <= 1.9 ms."""
    rng = np.random.default_rng(42)
    wave = (rng.standard_normal(SR * 12) * 0.05).astype(np.float32)
    ts = np.arange(0.0, 12.0, 0.5, dtype=np.float64)

    base = extract_features_from_waveform_v23(wave, ts)
    assert np.all(np.isfinite(base)), "Non-finite values in v2.3 features!"

    max_diff = 0.0
    for step_idx in (1, 2, 5, 10, 15, 20):
        t_cut = ts[step_idx]
        cut_sample = int(round(t_cut * SR))
        w_pert = wave.copy()
        w_pert[cut_sample:] = rng.standard_normal(len(w_pert) - cut_sample).astype(np.float32) * 5.0
        pert = extract_features_from_waveform_v23(w_pert, ts)
        diff = float(np.max(np.abs(base[: step_idx + 1] - pert[: step_idx + 1])))
        max_diff = max(max_diff, diff)
    assert max_diff == 0.0, f"CAUSALITY VIOLATION! max_diff={max_diff}"

    buf_1s = (rng.standard_normal(BUF_SAMPLES) * 0.05).astype(np.float32)
    tail4 = np.full(4, 0.02, dtype=np.float64)
    lat = benchmark_cpu_latency(
        lambda: compute_1step_raw_features_v23(buf_1s, tail4),
        n_warmup=30,
        n_runs=250,
        force_single_thread=True,
    )
    mean_ms = float(lat["mean_ms"])
    print(
        f"[V2.3 AUDIO SELF-TEST PASS] hop={HOP_LEN} k={HPSS_KERNEL} | "
        f"causality max_abs_diff={max_diff:.6f} | "
        f"CPU threads=1 1-step mean={mean_ms:.3f} ms, p95={lat['p95_ms']:.3f} ms"
    )
    assert mean_ms <= 1.9, f"Latency gate failed: {mean_ms:.3f} ms > 1.9 ms!"
    return {"causality_max_diff": max_diff, "cpu_1step_ms": lat}


def _process_single_video(vid: str, ts: np.ndarray) -> Tuple[str, np.ndarray, bool]:
    wave = download_and_decode_audio_zero_storage(vid)
    if wave is not None and len(wave) > 0:
        feats = extract_features_from_waveform_v23(wave, ts)
        return vid, feats, True
    return vid, np.zeros((len(ts), 6), dtype=np.float32), False


def run_extraction_full250(
    target_vids: Sequence[str],
    ts_by_vid: Dict[str, np.ndarray],
    max_workers: int = 3,
) -> Tuple[set, List[str]]:
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    existing_df = (
        pd.read_parquet(OUT_PARQUET)
        if OUT_PARQUET.exists()
        else pd.DataFrame(columns=["video_id", "timestamp_sec"] + list(AUDIO_REFINED_COLS))
    )
    done_vids = set(existing_df["video_id"].astype(str).unique().tolist())

    status_path = STATUS_DIR / "extraction_status.json"
    st_json = json.load(open(status_path, encoding="utf-8")) if status_path.exists() else {"succeeded": [], "failed": []}
    succeeded = set(st_json.get("succeeded", []))
    failed = set(st_json.get("failed", []))

    todo = [v for v in target_vids if v not in done_vids]
    print(f"[AudioV23] Target={len(target_vids)}, already_done={len(done_vids)}, todo={len(todo)}, workers={max_workers}")

    if not todo:
        return succeeded, sorted(failed)

    new_chunks: List[pd.DataFrame] = []
    t0 = time.perf_counter()
    completed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_single_video, vid, ts_by_vid[vid]): vid for vid in todo}
        for fut in concurrent.futures.as_completed(futs):
            vid, feats, ok = fut.result()
            completed += 1
            if ok:
                succeeded.add(vid)
                failed.discard(vid)
            else:
                failed.add(vid)

            ts = ts_by_vid[vid]
            chunk = pd.DataFrame({"video_id": vid, "timestamp_sec": ts.astype(np.float64)})
            for j, col in enumerate(AUDIO_REFINED_COLS):
                chunk[col] = feats[:, j]
            new_chunks.append(chunk)

            if completed % 5 == 0 or completed == len(todo):
                existing_df = pd.concat([existing_df] + new_chunks, ignore_index=True)
                existing_df = existing_df.drop_duplicates(subset=["video_id", "timestamp_sec"], keep="last")
                existing_df = existing_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
                tmp_pq = OUT_PARQUET.with_suffix(".parquet.tmp")
                existing_df.to_parquet(tmp_pq, index=False)
                os.replace(tmp_pq, OUT_PARQUET)
                new_chunks = []
                with open(status_path, "w", encoding="utf-8") as f:
                    json.dump({"succeeded": sorted(succeeded), "failed": sorted(failed)}, f, indent=2)
                print(
                    f"  [{completed}/{len(todo)}] saved {len(existing_df)} rows | "
                    f"ok={len(succeeded)} fail={len(failed)} | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    return succeeded, sorted(failed)


def run_distribution_audit() -> Dict[str, Any]:
    """Compare old hop=160 clipped vs new hop=320 unclipped log1p distributions & univariate AUROCs."""
    assert OUT_PARQUET.exists(), f"Missing {OUT_PARQUET}"
    new_df = pd.read_parquet(OUT_PARQUET)
    old_df = pd.read_parquet(OLD_PARQUET) if OLD_PARQUET.exists() else None

    train_df = pd.read_csv(TRAIN_CSV, usecols=["video_id", "timestamp_sec", "is_jumpscare_event"])
    train_df["video_id"] = train_df["video_id"].astype(str)
    train_df["ts_key"] = np.rint(train_df["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)

    hitl = pd.read_csv(HITL_CSV)
    hitl = hitl[hitl["human_label"].isin(["true_scare", "false_label", "hard_neg"])].copy()
    hitl["y_bin"] = (hitl["human_label"] == "true_scare").astype(int)
    hitl["ts_key"] = np.rint(np.round(hitl["timestamp_sec"].to_numpy(dtype=np.float64) * 2.0) / 2.0 * 10.0).astype(np.int64)

    def _summarize(df: pd.DataFrame, is_old: bool) -> Dict[str, Any]:
        d = df.copy()
        d["video_id"] = d["video_id"].astype(str)
        d["ts_key"] = np.rint(d["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
        m_all = train_df.merge(d[["video_id", "ts_key"] + list(AUDIO_REFINED_COLS)], on=["video_id", "ts_key"], how="inner")
        m_hitl = hitl.merge(d[["video_id", "ts_key"] + list(AUDIO_REFINED_COLS)], on=["video_id", "ts_key"], how="inner")

        stats: Dict[str, Any] = {"n_rows": int(len(d)), "n_videos": int(d["video_id"].nunique()), "features": {}}
        y_all = m_all["is_jumpscare_event"].to_numpy()
        y_h = m_hitl["y_bin"].to_numpy()
        for col in AUDIO_REFINED_COLS:
            arr = d[col].to_numpy(dtype=np.float64)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            ceil_val = 100.0 if is_old else float(np.log1p(1e4))
            pct_ceil = float(100.0 * np.mean(arr >= ceil_val - 1e-4)) if col in ("hpss_perc_surge", "hpss_harm_hf_surge") else 0.0
            auc_all = float(roc_auc_score(y_all, m_all[col].to_numpy(dtype=np.float64)))
            auc_h = float(roc_auc_score(y_h, m_hitl[col].to_numpy(dtype=np.float64)))
            stats["features"][col] = {
                "p50": round(float(np.percentile(arr, 50)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "p99": round(float(np.percentile(arr, 99)), 4),
                "max": round(float(np.max(arr)), 4),
                "skew": round(float(scipy_skew(arr)), 4),
                "pct_at_ceiling": round(pct_ceil, 4),
                "n_nan_inf": n_nan + n_inf,
                "auroc_all_frames": round(auc_all, 4),
                "auroc_hitl100": round(auc_h, 4),
            }
        return stats

    audit = {
        "new_v23_hop320_log1p": _summarize(new_df, is_old=False),
        "old_v22_hop160_clipped": _summarize(old_df, is_old=True) if old_df is not None else {},
    }
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATUS_DIR / "distribution_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n[DISTRIBUTION AUDIT: v2.2 hop=160 clipped vs v2.3 hop=320 unclipped log1p]")
    for col in AUDIO_REFINED_COLS:
        n_s = audit["new_v23_hop320_log1p"]["features"][col]
        o_s = audit["old_v22_hop160_clipped"]["features"][col] if old_df is not None else {}
        print(
            f"  {col:26s} | OLD skew={o_s.get('skew',0):+6.2f} p99={o_s.get('p99',0):6.2f} ceil={o_s.get('pct_at_ceiling',0):5.2f}% auc={o_s.get('auroc_all_frames',0):.4f}/{o_s.get('auroc_hitl100',0):.4f}"
            f" || NEW skew={n_s['skew']:+6.2f} p99={n_s['p99']:6.2f} ceil={n_s['pct_at_ceiling']:5.2f}% auc={n_s['auroc_all_frames']:.4f}/{n_s['auroc_hitl100']:.4f}"
        )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="SnapGuard v2.3 Native Fast Unclipped log1p Audio Extractor")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--mode", choices=["full250"], default="full250")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    if args.audit_only:
        run_distribution_audit()
        return

    st = run_self_test()
    if args.self_test:
        return

    df_keys = pd.read_csv(TRAIN_CSV, usecols=["video_id", "timestamp_sec"])
    df_keys["video_id"] = df_keys["video_id"].astype(str)
    df_keys = df_keys.sort_values(["video_id", "timestamp_sec"], kind="mergesort")
    ts_by_vid = {vid: grp["timestamp_sec"].to_numpy(dtype=np.float64) for vid, grp in df_keys.groupby("video_id", sort=False)}
    all_vids = sorted(ts_by_vid.keys())

    succeeded, failed = run_extraction_full250(all_vids, ts_by_vid, max_workers=args.workers)
    summary = {
        "hop_len": HOP_LEN,
        "hpss_kernel": HPSS_KERNEL,
        "total_videos": len(all_vids),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "failed_ids": failed,
        "success_rate": round(len(succeeded) / len(all_vids), 4),
        "causality_max_diff": st["causality_max_diff"],
        "cpu_1step_ms": st["cpu_1step_ms"],
    }
    with open(STATUS_DIR / "full250_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[V2.3 FULL250 DONE] ok={len(succeeded)}/{len(all_vids)} ({summary['success_rate']*100:.1f}%) fail={failed}")

    run_distribution_audit()


if __name__ == "__main__":
    main()
