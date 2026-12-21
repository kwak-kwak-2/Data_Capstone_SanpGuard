#!/usr/bin/env python3
"""
data_ETL.md 「3. 고정 신호처리 수식」을 글자 그대로 옮긴 파이썬 기준 구현 (numpy + pandas).
확장(JS)이 같은 값을 내는지 비교하는 데 쓴다. 실제 extract_features.py를 받으면 그것으로 교체·대조할 것.

사용:
  # 디코딩된 원시 데이터로 계산
  python reference_features.py --audio a.f32 --frames f.rgb --n N --out ref.csv
    a.f32   : 모노 float32 22,050Hz (ffmpeg -ac 1 -ar 22050 -f f32le 와 같은 형식)
    f.rgb   : 160x90 rgb24 프레임 N장 (ffmpeg fps=2,scale=160:90 -f rawvideo 와 같은 형식)
  # 영상 파일에서 바로 (ffmpeg 필요, 영상은 저장하지 않음)
  python reference_features.py --media video.mp4 --out ref.csv
"""
import argparse
import subprocess

import numpy as np
import pandas as pd

SR = 22050
SPF = 11025
N_FFT = 2048
HOP = 512
GATE = 0.005
HANN = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT))
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
STARTS = np.arange(0, SPF - N_FFT + 1, HOP)  # 0..8704, 18개
assert len(STARTS) == 18
W, H = 160, 90

COLS = ['rms', 'rms_surge', 'rms_deriv', 'attack_accel', 'sub_bass_ratio', 'bass_punch', 'hf_scream', 'hf_ratio',
        'spectral_flux', 'spectral_flatness', 'centroid_slope', 'ewma_diff_rms', 'flow_mag', 'flow_deriv',
        'visual_shock', 'darkness', 'darkness_deriv', 'ewma_diff_flow']


def audio_rows(audio, n):
    audio = np.clip(audio.astype(np.float64), -1.0, 1.0)
    need = n * SPF
    audio = np.pad(audio, (0, max(0, need - len(audio))))[:need]
    rows, prev_norm, prev_cent, prev_rms = [], None, 0.0, 0.0
    sub = (FREQS >= 20.0) & (FREQS <= 50.0)
    bass = (FREQS >= 80.0) & (FREQS <= 120.0)
    hf = (FREQS >= 2000.0) & (FREQS <= 5000.0)
    for t in range(n):
        chunk = audio[t * SPF:(t + 1) * SPF]
        raw = np.stack([chunk[s:s + N_FFT] for s in STARTS])
        sub_rms = np.sqrt(np.mean(raw ** 2, axis=1))
        rms = float(sub_rms.max())
        power = np.abs(np.fft.rfft(raw * HANN, n=N_FFT, axis=1)) ** 2 / N_FFT
        total = power.sum(axis=1)
        gate = (sub_rms >= GATE) & (total > 0.0)
        sbr = np.where(gate, power[:, sub].sum(1) / (total + 1e-12), 0.0).mean()
        hfr = np.where(gate, power[:, hf].sum(1) / (total + 1e-12), 0.0).mean()
        bp = np.sqrt(power[:, bass].mean(1).max())
        hs = np.sqrt(power[:, hf].mean(1).max())
        pm = power.mean(0)
        mag = np.sqrt(pm)
        nrm = np.linalg.norm(mag)
        spec_norm = np.zeros_like(mag) if (rms < GATE or nrm <= 0) else mag / (nrm + 1e-12)
        flux = 0.0 if t == 0 else float(np.linalg.norm(np.maximum(0.0, spec_norm - prev_norm)))
        flat = float(np.exp(np.mean(np.log(pm + 1e-12))) / (np.mean(pm) + 1e-8))
        cent = 0.0 if (rms < GATE or mag.sum() <= 0) else float((FREQS * mag).sum() / (mag.sum() + 1e-12) / 11025.0)
        slope = 0.0 if t == 0 else (cent - prev_cent if (rms >= GATE and prev_rms >= GATE) else 0.0)
        rows.append(dict(rms=rms, sub_bass_ratio=sbr, bass_punch=bp, hf_scream=hs, hf_ratio=hfr,
                         spectral_flux=flux, spectral_flatness=flat, centroid_slope=slope))
        prev_norm, prev_cent, prev_rms = spec_norm, cent, rms
    return rows


OFFS = sorted([(np.sqrt(dy * dy + dx * dx), dy, dx) for dy in range(-4, 5) for dx in range(-4, 5) if (dy, dx) != (0, 0)])


def flow(cur, prev):
    mags = []
    for y0 in range(4, 77, 8):
        for x0 in range(4, 149, 8):
            c = cur[y0:y0 + 8, x0:x0 + 8]
            best_sad = np.abs(c - prev[y0:y0 + 8, x0:x0 + 8]).sum() - 0.32
            best = 0.0
            for m, dy, dx in OFFS:
                s = np.abs(c - prev[y0 + dy:y0 + dy + 8, x0 + dx:x0 + dx + 8]).sum()
                if s < best_sad - 1e-9:
                    best_sad, best = s, m
            mags.append(best)
    assert len(mags) == 190
    return float(np.mean(mags))


def video_rows(frames):
    rows, prev = [], None
    for f in frames:
        g = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]) / 255.0
        rows.append(dict(darkness=1.0 - g.mean(),
                         visual_shock=0.0 if prev is None else float(np.abs(g - prev).mean()),
                         flow_mag=0.0 if prev is None else flow(g, prev)))
        prev = g
    return rows


def features(audio, frames):
    n = len(frames)
    df = pd.DataFrame([{**a, **v} for a, v in zip(audio_rows(audio, n), video_rows(frames))])
    df['rms_surge'] = (df['rms'] - df['rms'].shift(1).rolling(window=10, min_periods=1).mean()).fillna(0.0).clip(lower=0.0)
    df['rms_deriv'] = df['rms'].diff().fillna(0.0)
    df['attack_accel'] = df['rms_deriv'].diff().fillna(0.0)
    df['ewma_diff_rms'] = df['rms'].ewm(alpha=0.60, adjust=False).mean() - df['rms'].ewm(alpha=0.15, adjust=False).mean()
    df['flow_deriv'] = df['flow_mag'].diff().fillna(0.0)
    df['darkness_deriv'] = df['darkness'].diff().fillna(0.0)
    df['ewma_diff_flow'] = df['flow_mag'].ewm(alpha=0.60, adjust=False).mean() - df['flow_mag'].ewm(alpha=0.15, adjust=False).mean()
    df.insert(0, 'timestamp_sec', np.arange(n) * 0.5)
    return df[['timestamp_sec'] + COLS].replace([np.inf, -np.inf], 0.0).fillna(0.0)


def decode(media):
    v = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-i', media, '-an', '-vf',
                        'fps=2,scale=160:90:flags=bilinear', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'],
                       capture_output=True, check=True).stdout
    a = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-i', media, '-vn', '-ac', '1',
                        '-ar', '22050', '-f', 'f32le', 'pipe:1'], capture_output=True, check=True).stdout
    frames = np.frombuffer(v, np.uint8).reshape(-1, H, W, 3).astype(np.float64)
    return np.frombuffer(a, np.float32), frames


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--media')
    p.add_argument('--audio')
    p.add_argument('--frames')
    p.add_argument('--n', type=int)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.media:
        audio, frames = decode(a.media)
    else:
        audio = np.fromfile(a.audio, np.float32)
        frames = np.fromfile(a.frames, np.uint8).reshape(a.n, H, W, 3).astype(np.float64)
    features(audio, frames).to_csv(a.out, index=False, float_format='%.17g')
    print(f'{len(frames)} rows -> {a.out}')
