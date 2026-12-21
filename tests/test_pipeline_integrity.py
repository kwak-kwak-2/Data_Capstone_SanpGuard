"""Unit and integration tests for SnapGuard refactored data/feature/modeling pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build_causal_features as bcf  # noqa: E402
import build_meta_desync_features as bmdf  # noqa: E402
import collect_urls as cu  # noqa: E402
import common  # noqa: E402
import extract_features as ef  # noqa: E402
import train_lgbm_baseline as tlb  # noqa: E402


def _make_synthetic_dataset(n_frames: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for vid, onset_idx in (("yt_aaaaaaaaaaa", 12), ("yt_bbbbbbbbbbb", 20)):
        for i in range(n_frames):
            ts = round(i * 0.5, 1)
            rms = 0.02 if i != onset_idx else 0.75
            rows.append(
                {
                    "video_id": vid,
                    "timestamp_sec": ts,
                    "rms": rms,
                    "rms_surge": 0.0 if i != onset_idx else 0.7,
                    "rms_deriv": 0.0 if i != onset_idx else 0.73,
                    "attack_accel": 0.0 if i != onset_idx else 0.73,
                    "sub_bass_ratio": 0.1,
                    "bass_punch": 0.2 if i != onset_idx else 2.5,
                    "hf_scream": 0.01 if i != onset_idx else 0.4,
                    "hf_ratio": 0.03 if i != onset_idx else 0.45,
                    "spectral_flux": 0.2 if i != onset_idx else 0.9,
                    "spectral_flatness": 0.02,
                    "centroid_slope": 0.01,
                    "ewma_diff_rms": 0.0 if i != onset_idx else 0.3,
                    "flow_mag": 0.5 if i != onset_idx else 4.0,
                    "flow_deriv": 0.0 if i != onset_idx else 3.5,
                    "visual_shock": 0.01 if i != onset_idx else 0.5,
                    "darkness": 0.85,
                    "darkness_deriv": 0.0 if i != onset_idx else -0.4,
                    "ewma_diff_flow": 0.0 if i != onset_idx else 1.5,
                    "is_jumpscare": 1 if abs(i - onset_idx) <= 2 else 0,
                    "is_jumpscare_onset": 1 if i == onset_idx else 0,
                }
            )
    return pd.DataFrame(rows)


class PipelineIntegrityTests(unittest.TestCase):
    def test_whitelist_schema_parity(self) -> None:
        wl_path = ROOT / "modeling_info" / "modeling_share" / "contracts" / "feature_whitelist.json"
        wl = json.loads(wl_path.read_text(encoding="utf-8"))
        expected_42 = common.ORIG_18D + common.LEVEL1_15D + common.NEW_9D
        wl_union = wl["audio_cols"] + wl["video_cols"] + wl["cross_meta_cols"]
        self.assertEqual(len(expected_42), 42)
        self.assertEqual(len(set(expected_42)), 42)
        self.assertEqual(sorted(wl_union), sorted(expected_42))
        self.assertEqual(wl["forbidden_target_cols"], common.TARGETS)

    def test_youtube_id_and_keyword_filters(self) -> None:
        self.assertEqual(
            common.extract_youtube_id("https://www.youtube.com/watch?v=-712lIK9DE8"),
            "-712lIK9DE8",
        )
        self.assertEqual(common.extract_youtube_id("https://youtu.be/02dXrKji15U?t=12"), "02dXrKji15U")
        self.assertEqual(common.find_excluded_keyword("Horror Short Gameplay", ""), "gameplay")
        self.assertIsNone(common.find_excluded_keyword("The Creature in the Basement", "Short horror film"))

    def test_dsp_noise_gate_and_static_flow(self) -> None:
        silent_chunk = np.zeros(ef.SAMPLES_PER_FRAME, dtype=np.float64)
        feats, spec = ef.compute_audio_frame_features(silent_chunk, None)
        self.assertEqual(feats["rms"], 0.0)
        self.assertEqual(feats["spectral_flux"], 0.0)
        self.assertEqual(feats["sub_bass_ratio"], 0.0)
        self.assertTrue(np.all(spec == 0.0))

        t = np.arange(ef.SAMPLES_PER_FRAME, dtype=np.float64) / ef.SR
        tone = 0.5 * np.sin(2.0 * np.pi * 3000.0 * t)
        loud_feats, _ = ef.compute_audio_frame_features(tone, spec)
        self.assertGreater(loud_feats["rms"], 0.3)
        self.assertGreater(loud_feats["hf_scream"], 0.05)

        gray = np.full((ef.VIDEO_HEIGHT, ef.VIDEO_WIDTH), 0.2, dtype=np.float64)
        self.assertEqual(ef.compute_single_scale_block_flow(gray, gray), 0.0)

    def test_causal_features_have_no_future_leakage(self) -> None:
        df1 = _make_synthetic_dataset(24)
        df2 = df1.copy()
        # Mutate future frames (timestamp >= 6.0s) in first video
        mask_future = (df2["video_id"] == "yt_aaaaaaaaaaa") & (df2["timestamp_sec"] >= 6.0)
        df2.loc[mask_future, ["rms", "hf_scream", "visual_shock", "darkness_deriv"]] = 0.99

        out1 = bcf.build_causal_dataset(df1)
        out2 = bcf.build_causal_dataset(df2)

        past_mask = (out1["video_id"] == "yt_aaaaaaaaaaa") & (out1["timestamp_sec"] < 6.0)
        feature_cols = common.ORIG_18D + common.LEVEL1_15D
        pd.testing.assert_frame_equal(
            out1.loc[past_mask, feature_cols].reset_index(drop=True),
            out2.loc[past_mask, feature_cols].reset_index(drop=True),
        )
        self.assertEqual(common.verify_dataframe_integrity(out1), (0, 0))

    def test_meta_desync_schema_and_event_target(self) -> None:
        df_causal = bcf.build_causal_dataset(_make_synthetic_dataset(30))
        meta = pd.DataFrame(
            [
                {"video_id": "yt_aaaaaaaaaaa", "duration_sec": 15.0},
                {"video_id": "yt_bbbbbbbbbbb", "duration_sec": 15.0},
            ]
        )
        out = bmdf.build(df_causal, meta)
        self.assertEqual(out.shape, (60, 48))
        self.assertEqual(list(out.columns[-4:]), common.TARGETS)
        self.assertEqual(common.verify_dataframe_integrity(out.drop(columns=["video_id"])), (0, 0))

        # yt_aaaaaaaaaaa has onset at index 12 (timestamp=6.0s); event covers [5.5s, 7.5s] -> 5 frames
        va = out[out["video_id"] == "yt_aaaaaaaaaaa"]
        ev_ts = va.loc[va["is_jumpscare_event"] == 1, "timestamp_sec"].tolist()
        self.assertEqual(ev_ts, [5.5, 6.0, 6.5, 7.0, 7.5])

    def test_lgbm_feature_names_match_saved_models(self) -> None:
        df = _make_synthetic_dataset(20)
        for lookahead, model_name in ((False, "lgbm_causal_0s.txt"), (True, "lgbm_lookahead_05s.txt")):
            model_path = ROOT / "models" / model_name
            if not model_path.exists():
                continue
            _, feat_cols = tlb.build_features(df, lookahead_05s=lookahead)
            booster = lgb.Booster(model_file=str(model_path))
            self.assertEqual(feat_cols, booster.feature_name())

    def test_collect_urls_append_preserves_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / "urls.txt"
            urls_file.write_text(
                "# existing\nhttps://www.youtube.com/watch?v=-712lIK9DE8,short_film,standard\n",
                encoding="utf-8",
            )
            fake_detail = [
                {
                    "id": "02dXrKji15U",
                    "snippet": {
                        "title": "Monster Short Film",
                        "description": "creature horror",
                        "channelTitle": "ALTER",
                        "defaultAudioLanguage": "en",
                        "liveBroadcastContent": "none",
                    },
                    "contentDetails": {"duration": "PT5M00S"},
                    "status": {"privacyStatus": "public", "license": "youtube"},
                }
            ]
            with (
                patch.object(cu, "resolve_channel_id", return_value="UC_TEST"),
                patch.object(cu, "search_video_ids", return_value=["02dXrKji15U"]),
                patch.object(cu, "fetch_video_details", return_value=fake_detail),
            ):
                cu.collect_urls(
                    api_key="dummy",
                    output_path=urls_file,
                    max_shorts=1,
                    append=True,
                )
            content = urls_file.read_text(encoding="utf-8")
            self.assertIn("-712lIK9DE8", content)
            self.assertIn("02dXrKji15U", content)


if __name__ == "__main__":
    unittest.main()
