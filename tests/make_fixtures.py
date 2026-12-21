#!/usr/bin/env python3
"""테스트용 합성 데이터 (실제 영상 아님): 무음·잡음·사인파·비명형 고음·저음 충격·클리핑 / 움직이는 사각형·섬광·암전·컷"""
import os
import sys

import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(251)
N = 40  # 20초
SR, SPF, W, H = 22050, 11025, 160, 90
t = np.arange(N * SPF) / SR
a = np.zeros_like(t)
a += np.where((t >= 3) & (t < 6), rng.normal(0, 0.02, t.size), 0)
a += np.where((t >= 6) & (t < 9), 0.2 * np.sin(2 * np.pi * 440 * t), 0)
a += np.where((t >= 10.1) & (t < 11.0), rng.normal(0, 0.5, t.size) * np.sin(2 * np.pi * 3000 * t), 0)
a += np.where((t >= 14) & (t < 14.4), 0.9 * np.sin(2 * np.pi * 100 * t) * np.exp(-(t - 14) * 8), 0)
a += np.where((t >= 16) & (t < 16.5), 1.6 * np.sin(2 * np.pi * 35 * t), 0)  # 클리핑
a += np.where(t >= 17, rng.normal(0, 0.003, t.size), 0)  # 게이트 경계 근처
a.astype(np.float32).tofile(f'{out}/audio.f32')

yy, xx = np.mgrid[0:H, 0:W]
frames = []
for i in range(N):
    sec = i / 2
    base = 40 + 60 * (xx / W) + 20 * np.sin(yy / 7 + i)
    if sec < 2:
        base = base * 0.1  # 암전
    img = np.stack([base, base * 0.9, base * 1.1], -1)
    cx, cy = int(20 + 6 * i) % (W - 20), int(30 + 3 * np.sin(i)) % (H - 20)
    img[cy:cy + 16, cx:cx + 16] = [220, 60, 60]
    if sec == 10.0:
        img[:] = 250  # 섬광
    if sec >= 14:
        img = img[:, ::-1] * 0.7 + 30  # 컷
    img += rng.normal(0, 2, img.shape)
    frames.append(np.clip(img, 0, 255).astype(np.uint8))
np.stack(frames).tofile(f'{out}/frames.rgb')
print(N)
