"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
PCA_DIM = 32
SEMANTIC_AUDIO_COLS = [
    "vad_speech_prob",
    "time_since_last_speech_sec",
    "yamnet_speech",
    "yamnet_whisper",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "yamnet_breathing",
    "yamnet_heartbeat",
    "yamnet_footsteps",
    "yamnet_door",
    "yamnet_creak",
    "yamnet_growl_groan",
    "yamnet_explosion",
]
SEMANTIC_VIDEO_COLS = [
    "flow_radial_div",
    "is_shot_cut",
    "shot_duration_sec",
    "num_faces",
    "face_center_offset",
    "max_face_area_ratio",
]
SEMANTIC_CROSS_COLS = [
    "jcut_aud_drop_before_cut",
    "jcut_aud_surge_before_cut",
]
SEMANTIC_ALL_COLS = SEMANTIC_AUDIO_COLS + SEMANTIC_VIDEO_COLS + SEMANTIC_CROSS_COLS
YAMNET_PCA_COLS = [f"yamnet_pca_{i}" for i in range(PCA_DIM)]
MNV3_PCA_COLS = [f"mnv3_pca_{i}" for i in range(PCA_DIM)]
