"""Integration tests for the authoritative `modeling_info/modeling_share` (v2.3-Asym) artifacts."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SHARE_DIR = ROOT / "modeling_info" / "modeling_share"
DEPLOY_DIR = ROOT / "deploy" / "v23_asym_package"
if str(SHARE_DIR) not in sys.path:
    sys.path.insert(0, str(SHARE_DIR))


class V23ModelingInfoTests(unittest.TestCase):
    def test_v23_artifacts_load_and_match_specs(self) -> None:
        stacker_path = DEPLOY_DIR / "v23_stacker_5fold.json"
        gbdt_path = DEPLOY_DIR / "gbdt_v23" / "lgbm_ev_fold0.txt"
        dl_path = DEPLOY_DIR / "m4f_models" / "fold0_best.pt"
        init_logits_path = DEPLOY_DIR / "preprocessors" / "lgbm_init_logits.json"
        cleaned_gt_path = SHARE_DIR / "data" / "labels_v2_hitl_cleaned.json"

        self.assertTrue(stacker_path.exists())
        self.assertTrue(gbdt_path.exists())
        self.assertTrue(dl_path.exists())
        self.assertTrue(init_logits_path.exists())
        self.assertTrue(cleaned_gt_path.exists())

        stacker = json.loads(stacker_path.read_text(encoding="utf-8"))
        self.assertEqual(stacker["model_version"], "v2.3-Asym")

        booster = lgb.Booster(model_file=str(gbdt_path))
        self.assertEqual(booster.num_feature(), 103)

        from src.models.m4_final import M4FinalNet

        ckpt = torch.load(dl_path, map_location="cpu", weights_only=True)
        model = M4FinalNet(**ckpt["config"]).eval()
        model.load_state_dict(ckpt["state_dict"])
        self.assertEqual(model.input_dim, 86)

    def test_sampling_crop_rules(self) -> None:
        from src.sampling import HN_CROP_HALF_WINDOW_SEC, ONSET_CROP_HALF_WINDOW_SEC, build_train_crops

        self.assertEqual(ONSET_CROP_HALF_WINDOW_SEC, 60.0)
        self.assertEqual(HN_CROP_HALF_WINDOW_SEC, 30.0)

        # Build synthetic 2-video dataset (500s each = 1000 frames per video)
        rows = []
        for vid, onset_sec in (("yt_aaaaaaaaaaa", 200.0), ("yt_bbbbbbbbbbb", -1.0)):
            for i in range(1000):
                ts = round(i * 0.5, 1)
                is_on = 1 if abs(ts - onset_sec) < 1e-6 else 0
                rows.append(
                    {
                        "video_id": vid,
                        "timestamp_sec": ts,
                        "is_jumpscare_onset": is_on,
                        "rms_surge": 0.8 if (is_on or (vid == "yt_bbbbbbbbbbb" and ts == 250.0)) else 0.01,
                        "hf_scream": 0.5 if (is_on or (vid == "yt_bbbbbbbbbbb" and ts == 250.0)) else 0.01,
                        "visual_shock": 0.4 if (is_on or (vid == "yt_bbbbbbbbbbb" and ts == 250.0)) else 0.01,
                        "abs_darkness_deriv": 0.3 if (is_on or (vid == "yt_bbbbbbbbbbb" and ts == 250.0)) else 0.01,
                    }
                )
        df = pd.DataFrame(rows)
        cropped, stats = build_train_crops(df)
        self.assertGreaterEqual(stats["hn_share"], 0.10)
        self.assertLessEqual(stats["hn_share"], 0.20)
        self.assertIn("is_hard_negative", cropped.columns)


if __name__ == "__main__":
    unittest.main()
