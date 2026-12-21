"""틱 단위 전조(semantic) 피처. src/extract_precursor_features.py 의 extract_for_video 를 한 틱씩 돌도록 옮긴 것.

원본은 영상 전체를 받아 처리하지만 계산은 모두 인과적(과거만 봄)이라, 같은 순서로 한 틱씩 하면 같은 값이 나온다.
다른 점: 원본은 ffmpeg 로 16kHz·320x180 을 직접 디코딩하고, 여기서는 확장이 보낸 22,050Hz·최대 320x180 을 바꿔 쓴다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

SR16 = 16000
TICK16 = 8000
YAMNET_SAMPLES = 15360
SILERO_CHUNK = 512

# yamnet_class_map.csv (AudioSet) 의 index. extract_precursor_features.YAMNET_CLASS_SPEC 와 같은 순서
YAMNET_CLASSES: List[Tuple[str, List[int]]] = [
    ("yamnet_speech", [0]),
    ("yamnet_whisper", [12]),
    ("yamnet_scream", [11]),
    ("yamnet_music", [132]),
    ("yamnet_silence", [494]),
    ("yamnet_breathing", [36]),
    ("yamnet_heartbeat", [59]),
    ("yamnet_footsteps", [48]),
    ("yamnet_door", [348]),
    ("yamnet_creak", [480]),
    ("yamnet_growl_groan", [74, 33]),
    ("yamnet_explosion", [420]),
]
SEMANTIC_COLS = [
    "vad_speech_prob", "time_since_last_speech_sec", "flow_radial_div", "is_shot_cut", "shot_duration_sec",
    "num_faces", "face_center_offset", "max_face_area_ratio", "jcut_aud_drop_before_cut", "jcut_aud_surge_before_cut",
] + [c for c, _ in YAMNET_CLASSES]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _ort(path: Path, threads: int) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])


class PrecursorModels:
    """서버가 켜질 때 한 번 로딩. 세션끼리 공유 (Silero 상태는 세션마다 따로)."""

    def __init__(self, models_dir: Path, threads: int = 2) -> None:
        self.yamnet = _ort(models_dir / "yamnet_fp32.onnx", threads)
        self.mnv3 = _ort(models_dir / "mobilenetv3_fp32.onnx", threads)
        # 원본: MediaPipe 가 있으면 그것, 없으면 Haar. 민재 환경은 Haar 로 보임 (Windows ASCII 경로 우회 코드)
        self.haar = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        if self.haar.empty():
            raise RuntimeError("Haar cascade 로딩 실패")

    def new_vad(self):
        import silero_vad

        m = silero_vad.load_silero_vad(onnx=True)
        m.reset_states()
        return m

    def detect_faces(self, rgb320: np.ndarray) -> Tuple[int, float, float]:
        h, w = rgb320.shape[:2]
        gray = cv2.cvtColor(rgb320, cv2.COLOR_RGB2GRAY)
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
        boxes = [(fx / w, fy / h, fw / w, fh / h) for fx, fy, fw, fh in faces]
        if not boxes:
            return 0, 0.0, 0.0
        areas = [max(0.0, bw) * max(0.0, bh) for _, _, bw, bh in boxes]
        b = int(np.argmax(areas))
        bx, by, bw, bh = boxes[b]
        off = float(np.hypot(bx + bw * 0.5 - 0.5, by + bh * 0.5 - 0.5) / 0.7071)
        return len(boxes), float(areas[b]), min(1.0, off)

    def mnv3_emb(self, rgb320: np.ndarray) -> np.ndarray:
        img = cv2.resize(rgb320, (224, 224), interpolation=cv2.INTER_LINEAR)
        x = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        return self.mnv3.run(None, {"image": x})[0][0].astype(np.float32)


def radial_flow(prev_gray: np.ndarray, cur_gray: np.ndarray) -> float:
    flow = cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 2, 15, 2, 5, 1.1, 0)
    h, w = cur_gray.shape
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx, ry = xx - cx, yy - cy
    rn = np.sqrt(rx * rx + ry * ry) + 1e-6
    return float(np.mean(flow[..., 0] * rx / rn + flow[..., 1] * ry / rn))


class PrecursorState:
    """영상 하나 동안의 전조 피처 상태. push(i, audio16k_tick, bgr320) 를 틱 순서대로 부른다."""

    def __init__(self, models: PrecursorModels) -> None:
        self.m = models
        self.vad = models.new_vad()
        self.audio16 = np.zeros(0, dtype=np.float32)  # 영상 처음부터의 16kHz (길이 = 틱수 * 8000)
        self.vad_done = 0  # 처리한 Silero 청크 수
        self.chunk_probs: List[float] = []
        self.last_sp = -1.0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.last_cut_ts = 0.0
        self.bin_rms: List[float] = []
        self.rows: List[Dict[str, float]] = []
        self.yamnet_emb: List[np.ndarray] = []
        self.mnv3_emb: List[np.ndarray] = []
        self.t0: Optional[float] = None  # 세션 첫 틱 시각. 확장은 영상 중간부터 시작할 수 있어 소리 인덱스는 이 기준

    def push(self, ts: float, audio16_tick: np.ndarray, bgr320: np.ndarray) -> None:
        idx = len(self.rows)
        if self.t0 is None:
            self.t0 = float(ts)
        rel = float(ts) - self.t0  # self.audio16 안의 위치 (원본은 영상 처음부터라 ts 그대로)
        self.audio16 = np.concatenate([self.audio16, audio16_tick.astype(np.float32)])
        n_chunks = len(self.audio16) // SILERO_CHUNK
        import torch

        while self.vad_done < n_chunks:
            c = self.vad_done
            seg = torch.from_numpy(self.audio16[c * SILERO_CHUNK:(c + 1) * SILERO_CHUNK].copy())
            self.chunk_probs.append(float(self.vad(seg, SR16).item()))
            self.vad_done += 1
        c0 = int(round(rel * SR16)) // SILERO_CHUNK
        c1 = int(round((rel + 0.5) * SR16)) // SILERO_CHUNK
        c0 = max(0, min(c0, n_chunks))
        c1 = max(c0 + 1, min(c1, n_chunks)) if n_chunks > 0 else 0
        vad_p = float(np.mean(self.chunk_probs[c0:c1])) if c1 > c0 else 0.0
        if vad_p >= 0.45:
            self.last_sp = float(ts)
        since_sp = 0.0 if self.last_sp < 0 else float(ts - self.last_sp)

        # YAMNet: ts+0.5 에서 끝나는 0.96초
        end_s = int(round((rel + 0.5) * SR16))
        start_s = end_s - YAMNET_SAMPLES
        if start_s < 0:
            seg = np.zeros(YAMNET_SAMPLES, dtype=np.float32)
            valid = self.audio16[0:max(0, end_s)]
            if len(valid):
                seg[-len(valid):] = valid
        else:
            seg = self.audio16[start_s:end_s]
            if len(seg) < YAMNET_SAMPLES:
                seg = np.pad(seg, (0, YAMNET_SAMPLES - len(seg)))
        seg = np.ascontiguousarray(seg, dtype=np.float32)
        tail = seg[-SR16 // 2:]
        self.bin_rms.append(float(np.sqrt(np.mean(tail * tail) + 1e-12)))
        scores, emb, _ = self.m.yamnet.run(None, {"waveform": seg})
        sc = scores[0]
        row: Dict[str, float] = {c: float(np.max(sc[ix])) for c, ix in YAMNET_CLASSES}
        self.yamnet_emb.append(emb[0].astype(np.float32))

        # 영상
        rgb = cv2.cvtColor(bgr320, cv2.COLOR_BGR2RGB)
        small_bgr = cv2.resize(bgr320, (160, 90))
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        is_cut = 0
        if self.prev_hist is not None and cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.42:
            is_cut = 1
            self.last_cut_ts = float(ts)
        self.prev_hist = hist
        jd = js = 0.0
        if is_cut and idx >= 2:
            pre_rms = self.bin_rms[idx - 1]
            b0 = max(0, idx - 5)
            base = float(np.mean(self.bin_rms[b0:idx - 1])) if idx - 1 > b0 else pre_rms
            jd = float(max(0.0, base - pre_rms) / (base + 1e-6))
            js = float(max(0.0, pre_rms - base) / (base + 1e-6))
        rad = radial_flow(self.prev_gray, small_gray) if self.prev_gray is not None else 0.0
        self.prev_gray = small_gray
        nf, fa, fo = self.m.detect_faces(rgb)
        self.mnv3_emb.append(self.m.mnv3_emb(rgb))

        row.update(
            vad_speech_prob=vad_p, time_since_last_speech_sec=since_sp, flow_radial_div=rad,
            is_shot_cut=float(is_cut), shot_duration_sec=float(ts - self.last_cut_ts), num_faces=float(nf),
            face_center_offset=fo, max_face_area_ratio=fa, jcut_aud_drop_before_cut=jd, jcut_aud_surge_before_cut=js,
        )
        self.rows.append(row)
