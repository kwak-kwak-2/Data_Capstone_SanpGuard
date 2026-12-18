"""Zero-Storage Level 2/3 Precursor & Semantic Feature Extractor (2 FPS / 0.5s).

Extracts high-level horror-grammar precursor features aligned 1:1 with
`data/trainGPU_v2.csv` `(video_id, timestamp_sec)` for GPU environments:

1. Suspense Acoustics (PyTorch AudioSet AST via `transformers` + SciPy):
   - `aud_speech`, `aud_silence`, `aud_music`, `aud_breathing`, `aud_whisper`,
     `aud_creak_door`, `aud_footsteps`, `aud_scream`
   - `time_since_last_speech_sec` (causal seconds since speech > 0.25)
   - `spectral_dissonance` (high-frequency spectral roughness proxy)
2. Cinematography & Editing (OpenCV + MediaPipe Face / Haar fallback):
   - `flow_radial_div` (Slow Dolly-in / Zoom-in vs pull-out divergence)
   - `flow_pan_mag` (lateral panning magnitude)
   - `is_shot_cut`, `shot_duration_sec`, `cuts_last_10s`
   - `num_faces`, `is_isolated_person`, `max_face_area_ratio`, `face_center_offset`
3. Semantic Context (OpenCLIP ViT-B/32 on GPU, batched):
   - 8 horror-precursor text prompt cosine similarities + `sem_hazard_ratio`
(`relative_progress` now lives in trainGPU_v2.csv)

Usage (on GPU PC):
  # 1. Install GPU dependencies once:
  #    pip install open_clip_torch transformers mediapipe torchaudio
  # 2. Run 50-video PoC first (~10-15 min):
  python src/extract_precursor_features.py --poc-50
  # 3. Merge PoC features with trainGPU_v2.csv:
  python src/extract_precursor_features.py --merge
  # 4. Expand to all 250 videos (~40-60 min, resumable):
  python src/extract_precursor_features.py --all --merge
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

# Ensure sibling import works whether invoked from root or src/
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extract_features import download_temp_youtube_stream, get_ffmpeg_executable  # noqa: E402


SEMANTIC_PROMPTS: List[Tuple[str, str]] = [
    ("sem_dark_doorway", "a person slowly opening a door into a dark room"),
    ("sem_mirror", "someone looking into a mirror in a dimly lit bathroom"),
    ("sem_flashlight", "a flashlight beam shining into a dark hallway or basement"),
    ("sem_looking_behind", "a scared person looking back over their shoulder into darkness"),
    ("sem_peeking", "peeking under a bed, behind a curtain, or through a doorway crack"),
    ("sem_creepy_figure", "a creepy shadowy monster or ghost lurking in the dark background"),
    ("sem_scared_closeup", "extreme close-up of a terrified face in dim horror lighting"),
    ("sem_normal_dialogue", "two people having a calm normal conversation in a well-lit room"),
]


class PrecursorModels:
    """Lazy-loaded GPU/CPU models for OpenCLIP, AudioSet AST, and Face Detection."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.clip_model = None
        self.clip_preprocess = None
        self.text_features = None
        self.ast_processor = None
        self.ast_model = None
        self.ast_label_groups: Dict[str, List[int]] = {}
        self.face_detector = None
        self.haar_cascade = None
        self._load_models()

    def _load_models(self) -> None:
        # 1. OpenCLIP ViT-B-32
        try:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self.device
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
            prompts = [p for _, p in SEMANTIC_PROMPTS]
            with torch.no_grad():
                tokens = tokenizer(prompts).to(self.device)
                tf = model.encode_text(tokens)
                tf = tf / tf.norm(dim=-1, keepdim=True)
            self.clip_model = model
            self.clip_preprocess = preprocess
            self.text_features = tf
            print(f"[Model] Loaded OpenCLIP ViT-B-32 on {self.device}")
        except Exception as exc:
            print(f"[Warn] OpenCLIP unavailable ({exc}); semantic columns will be 0.0")

        # 2. PyTorch AudioSet AST (MIT/ast-finetuned-audioset-10-10-0.4593)
        try:
            from transformers import ASTFeatureExtractor, ASTForAudioClassification

            repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
            self.ast_processor = ASTFeatureExtractor.from_pretrained(repo)
            self.ast_model = ASTForAudioClassification.from_pretrained(repo).to(self.device)
            self.ast_model.eval()
            id2label = {int(k): v.lower() for k, v in self.ast_model.config.id2label.items()}
            keywords = {
                "aud_speech": ["speech", "narration", "conversation"],
                "aud_silence": ["silence"],
                "aud_music": ["music", "synthesizer", "string section", "violin"],
                "aud_breathing": ["breathing", "gasp", "pant", "sigh"],
                "aud_whisper": ["whispering"],
                "aud_creak_door": ["creak", "door", "squeak"],
                "aud_footsteps": ["walk, footsteps"],
                "aud_scream": ["screaming", "shriek", "groan", "growling"],
            }
            for col, kws in keywords.items():
                self.ast_label_groups[col] = [
                    idx for idx, lbl in id2label.items() if any(kw in lbl for kw in kws)
                ]
            print(f"[Model] Loaded AudioSet AST on {self.device}")
        except Exception as exc:
            print(f"[Warn] AudioSet AST unavailable ({exc}); aud_* columns will be 0.0")

        # 3. MediaPipe FaceDetection or OpenCV Haar Cascade fallback
        try:
            import mediapipe as mp

            self.face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.45
            )
            print("[Model] Loaded MediaPipe FaceDetection")
        except Exception:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)
            print("[Model] Loaded OpenCV Haar Cascade face fallback")

    def detect_faces(self, rgb_frame: np.ndarray) -> Tuple[int, float, float]:
        """Return (num_faces, max_face_area_ratio, face_center_offset)."""
        h, w = rgb_frame.shape[:2]
        boxes: List[Tuple[float, float, float, float]] = []
        if self.face_detector is not None:
            res = self.face_detector.process(rgb_frame)
            if res.detections:
                for det in res.detections:
                    bb = det.location_data.relative_bounding_box
                    boxes.append((bb.xmin, bb.ymin, bb.width, bb.height))
        elif self.haar_cascade is not None:
            gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
            faces = self.haar_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4)
            for fx, fy, fw, fh in faces:
                boxes.append((fx / w, fy / h, fw / w, fh / h))

        if not boxes:
            return 0, 0.0, 0.0

        areas = [max(0.0, bw) * max(0.0, bh) for _, _, bw, bh in boxes]
        best_idx = int(np.argmax(areas))
        bx, by, bw, bh = boxes[best_idx]
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        offset = float(np.hypot(cx - 0.5, cy - 0.5) / 0.7071)
        return len(boxes), float(areas[best_idx]), min(1.0, offset)


def decode_audio_16k(video_path: str, wav_path: str) -> np.ndarray:
    """Decode mono 16kHz float32 audio via ffmpeg."""
    cmd = [
        get_ffmpeg_executable(),
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        wav_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return np.fromfile(wav_path, dtype=np.float32)


def compute_radial_and_pan(prev_gray: np.ndarray, cur_gray: np.ndarray) -> Tuple[float, float]:
    """Compute radial optical-flow divergence (dolly-in/zoom) and lateral pan magnitude."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, cur_gray, None, 0.5, 2, 15, 2, 5, 1.1, 0
    )
    h, w = cur_gray.shape
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = xx - cx
    ry = yy - cy
    rnorm = np.sqrt(rx * rx + ry * ry) + 1e-6
    ux, uy = rx / rnorm, ry / rnorm

    radial = float(np.mean(flow[..., 0] * ux + flow[..., 1] * uy))
    pan = float(np.hypot(np.mean(flow[..., 0]), np.mean(flow[..., 1])))
    return radial, pan


def extract_for_video(
    video_id: str,
    source_url: str,
    target_timestamps: np.ndarray,
    models: PrecursorModels,
) -> pd.DataFrame:
    """Zero-Storage extraction for one video aligned to `target_timestamps` (0.5s grid)."""
    tmp_dir = tempfile.mkdtemp(prefix=f"prec_{video_id}_")
    try:
        yt_id = video_id.replace("yt_", "", 1)
        video_path, meta = download_temp_youtube_stream(source_url, yt_id, tmp_dir)
        duration_sec = max(float(meta.get("duration_sec") or 0.0), float(target_timestamps[-1] + 0.5))

        # 1. Decode 16kHz audio and run AST on 2.0s causal sliding windows ending at t
        wav_path = os.path.join(tmp_dir, f"{video_id}.f32")
        audio = decode_audio_16k(video_path, wav_path)
        sr = 16000

        n_frames = len(target_timestamps)
        aud_cols = [
            "aud_speech",
            "aud_silence",
            "aud_music",
            "aud_breathing",
            "aud_whisper",
            "aud_creak_door",
            "aud_footsteps",
            "aud_scream",
        ]
        aud_scores = {c: np.zeros(n_frames, dtype=np.float32) for c in aud_cols}
        dissonance = np.zeros(n_frames, dtype=np.float32)

        # Causal 2.0s audio chunks ending at t (padded with zeros for t < 2.0s)
        win_len = 2 * sr
        chunks: List[np.ndarray] = []
        for idx, ts in enumerate(target_timestamps):
            end_s = int(round((ts + 0.5) * sr))
            start_s = end_s - win_len
            if start_s < 0:
                seg = np.zeros(win_len, dtype=np.float32)
                valid = audio[max(0, 0) : max(0, end_s)]
                if len(valid) > 0:
                    seg[-len(valid) :] = valid
            else:
                seg = audio[start_s:end_s]
                if len(seg) < win_len:
                    seg = np.pad(seg, (0, win_len - len(seg)))
            chunks.append(seg)

            # Lightweight spectral dissonance proxy (roughness in 500Hz~4kHz)
            tail = seg[-sr // 2 :]
            spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail))))
            if spec.sum() > 1e-8:
                freqs = np.fft.rfftfreq(len(tail), 1.0 / sr)
                band = spec[(freqs >= 500) & (freqs <= 4000)]
                if len(band) > 4:
                    dissonance[idx] = float(np.std(np.diff(band)) / (np.mean(band) + 1e-6))

        if models.ast_model is not None and models.ast_processor is not None:
            batch_size = 32
            for b0 in range(0, n_frames, batch_size):
                b1 = min(n_frames, b0 + batch_size)
                inputs = models.ast_processor(
                    chunks[b0:b1], sampling_rate=sr, return_tensors="pt"
                )
                inputs = {k: v.to(models.device) for k, v in inputs.items()}
                with torch.no_grad():
                    probs = torch.sigmoid(models.ast_model(**inputs).logits).cpu().numpy()
                for c in aud_cols:
                    idxs = models.ast_label_groups.get(c, [])
                    if idxs:
                        aud_scores[c][b0:b1] = probs[:, idxs].max(axis=1)

        # Causal time_since_last_speech_sec
        time_since_speech = np.zeros(n_frames, dtype=np.float32)
        last_sp = -1.0
        for idx, ts in enumerate(target_timestamps):
            if aud_scores["aud_speech"][idx] >= 0.25:
                last_sp = float(ts)
            time_since_speech[idx] = 0.0 if last_sp < 0 else float(ts - last_sp)

        # 2. Sample video frames at exact target_timestamps (0.5s grid)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        prev_gray: Optional[np.ndarray] = None
        prev_hist: Optional[np.ndarray] = None
        last_cut_ts = 0.0
        cut_times: List[float] = []

        radial_div = np.zeros(n_frames, dtype=np.float32)
        pan_mag = np.zeros(n_frames, dtype=np.float32)
        is_cut = np.zeros(n_frames, dtype=np.int32)
        shot_dur = np.zeros(n_frames, dtype=np.float32)
        cuts_10s = np.zeros(n_frames, dtype=np.int32)
        num_faces = np.zeros(n_frames, dtype=np.int32)
        is_isolated = np.zeros(n_frames, dtype=np.int32)
        face_area = np.zeros(n_frames, dtype=np.float32)
        face_offset = np.zeros(n_frames, dtype=np.float32)

        pil_images = []
        from PIL import Image

        for idx, ts in enumerate(target_timestamps):
            frame_idx = int(round(ts * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                bgr = np.zeros((270, 480, 3), dtype=np.uint8)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small_gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90))

            # Shot cut via HSV histogram Bhattacharyya distance
            hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if dist > 0.42:
                    is_cut[idx] = 1
                    last_cut_ts = float(ts)
                    cut_times.append(float(ts))
            prev_hist = hist
            shot_dur[idx] = float(ts - last_cut_ts)
            cuts_10s[idx] = sum(1 for ct in cut_times if (ts - 10.0) <= ct <= ts)

            if prev_gray is not None:
                r_div, p_mag = compute_radial_and_pan(prev_gray, small_gray)
                radial_div[idx] = r_div
                pan_mag[idx] = p_mag
            prev_gray = small_gray

            nf, fa, fo = models.detect_faces(rgb)
            num_faces[idx] = nf
            is_isolated[idx] = 1 if nf == 1 else 0
            face_area[idx] = fa
            face_offset[idx] = fo

            if models.clip_model is not None:
                pil_images.append(models.clip_preprocess(Image.fromarray(rgb)))

        cap.release()

        # 3. Batched OpenCLIP inference on GPU
        sem_scores = {name: np.zeros(n_frames, dtype=np.float32) for name, _ in SEMANTIC_PROMPTS}
        if models.clip_model is not None and pil_images:
            batch_size = 64
            for b0 in range(0, n_frames, batch_size):
                b1 = min(n_frames, b0 + batch_size)
                img_tensor = torch.stack(pil_images[b0:b1]).to(models.device)
                with torch.no_grad():
                    im_feat = models.clip_model.encode_image(img_tensor)
                    im_feat = im_feat / im_feat.norm(dim=-1, keepdim=True)
                    sims = (im_feat @ models.text_features.T).cpu().numpy()
                for k, (name, _) in enumerate(SEMANTIC_PROMPTS):
                    sem_scores[name][b0:b1] = sims[:, k]

        out = pd.DataFrame(
            {
                "video_id": video_id,
                "timestamp_sec": target_timestamps,
                "time_since_last_speech_sec": time_since_speech,
                "spectral_dissonance": dissonance,
                "flow_radial_div": radial_div,
                "flow_pan_mag": pan_mag,
                "is_shot_cut": is_cut,
                "shot_duration_sec": shot_dur,
                "cuts_last_10s": cuts_10s,
                "num_faces": num_faces,
                "is_isolated_person": is_isolated,
                "max_face_area_ratio": face_area,
                "face_center_offset": face_offset,
            }
        )
        for c in aud_cols:
            out[c] = aud_scores[c]
        for name, _ in SEMANTIC_PROMPTS:
            out[name] = sem_scores[name]

        horror_cols = [name for name, _ in SEMANTIC_PROMPTS if name != "sem_normal_dialogue"]
        out["sem_hazard_ratio"] = out[horror_cols].max(axis=1) - out["sem_normal_dialogue"]
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def select_poc_50(df_train: pd.DataFrame) -> List[str]:
    """Deterministically select 30 positive + 20 zero-jumpscare videos for PoC."""
    vid_pos = df_train.groupby("video_id")["is_jumpscare_onset"].sum()
    pos_vids = sorted(vid_pos[vid_pos > 0].index.tolist())
    neg_vids = sorted(vid_pos[vid_pos == 0].index.tolist())
    rng = np.random.default_rng(42)
    sel_pos = rng.choice(pos_vids, size=min(30, len(pos_vids)), replace=False).tolist()
    sel_neg = rng.choice(neg_vids, size=min(20, len(neg_vids)), replace=False).tolist()
    return sorted(sel_pos + sel_neg)


def merge_precursors(root: Path, out_csv: Path) -> None:
    """Merge extracted `data/precursor_features/*.csv` onto `data/trainGPU_v2.csv`."""
    base_df = pd.read_csv(root / "data" / "trainGPU_v2.csv")
    prec_dir = root / "data" / "precursor_features"
    files = sorted(prec_dir.glob("yt_*.csv"))
    if not files:
        raise FileNotFoundError(f"No precursor CSVs found in {prec_dir}")
    prec_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    merged = base_df.merge(prec_df, on=["video_id", "timestamp_sec"], how="inner")
    merged.to_csv(out_csv, index=False)
    print(f"Merged {len(files)} videos -> {out_csv} shape={merged.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2/3 Zero-Storage Precursor Feature Extractor")
    parser.add_argument("--poc-50", action="store_true", help="Extract 50-video balanced PoC")
    parser.add_argument("--all", action="store_true", help="Extract all 250 target videos")
    parser.add_argument("--video-ids", nargs="+", default=None)
    parser.add_argument("--merge", action="store_true", help="Merge extracted features with trainGPU_v2.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    train_df = pd.read_csv(root / "data" / "trainGPU_v2.csv", usecols=["video_id", "timestamp_sec", "is_jumpscare_onset"])
    meta_df = pd.read_csv(root / "data" / "meta_summation.csv").set_index("video_id")
    out_dir = root / "data" / "precursor_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_vids: List[str] = []
    if args.video_ids:
        target_vids = args.video_ids
    elif args.poc_50:
        target_vids = select_poc_50(train_df)
    elif args.all:
        target_vids = sorted(train_df["video_id"].unique().tolist())

    if target_vids:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        models = PrecursorModels(device=device)
        t_start = time.perf_counter()
        failed: List[str] = []
        for idx, vid in enumerate(target_vids, start=1):
            out_file = out_dir / f"{vid}.csv"
            if out_file.exists():
                print(f"[{idx}/{len(target_vids)}] {vid}: cached")
                continue
            url = str(meta_df.loc[vid, "source_url"])
            ts_arr = train_df.loc[train_df["video_id"] == vid, "timestamp_sec"].to_numpy()
            try:
                t_v = time.perf_counter()
                vdf = extract_for_video(vid, url, ts_arr, models)
                vdf.to_csv(out_file, index=False)
                print(f"[{idx}/{len(target_vids)}] {vid}: ok ({len(vdf)} rows, {time.perf_counter()-t_v:.1f}s)")
            except Exception as exc:
                failed.append(vid)
                print(f"[{idx}/{len(target_vids)}] {vid}: FAILED ({exc})")
        print(f"Done in {time.perf_counter()-t_start:.1f}s | failed={len(failed)} {failed}")

    if args.merge:
        merge_precursors(root, root / "data" / "trainGPU_v2_semantic.csv")


if __name__ == "__main__":
    main()
