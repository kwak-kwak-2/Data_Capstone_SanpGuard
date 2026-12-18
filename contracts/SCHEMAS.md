# contracts/SCHEMAS.md

All files are UTF-8. Keys are English snake_case.

## fold_splits.json
```json
{"schema":"snapguard-fold-splits/v1","splitter":"str","n_videos":250,
 "folds":[{"fold":0,"train_video_ids":["yt_..."],"val_video_ids":["yt_..."],
           "val_n_videos":50,"val_n_videos_with_js":28,"val_n_zero_js_videos":22,"val_n_onsets":46}]}
```
Invariants: val sets disjoint, union == 250 videos, train = complement of val.

## feature_whitelist.json
```json
{"schema":"snapguard-feature-whitelist/v1","n_input_features":42,
 "audio_cols":[],"video_cols":[],"cross_meta_cols":[],"log1p_skew_cols":[],
 "forbidden_target_cols":["is_jumpscare","is_jumpscare_onset","is_jumpscare_post","is_jumpscare_event"],
 "meta_id_cols":["video_id","timestamp_sec"]}
```
Invariant: audio + video + cross_meta == the 42 input columns, no overlap, no target in inputs.

## surprise_features.parquet
Columns: `video_id` (str), `timestamp_sec` (float, 0.5 s grid), `surprise_aud` (float), `surprise_vis` (float), `surprise_joint` (float). Residual of a self-supervised predictor trained on train-fold frames only (fold id stored in parquet metadata `fold`). One file per fold, `contracts/surprise_fold{k}.parquet`.

## feature_spec.json
```json
{"schema":"snapguard-feature-spec/v1","input_cols":["..."],"log1p_cols":["..."],
 "scaler":"RobustScaler","scaler_params":{"center":[],"scale":[]},"clip":[-5.0,5.0],
 "window_steps":{"past":0,"future":0},"buffer_sec":4.0,"fold":0}
```

## oof_predictions.parquet
Columns: `video_id`, `timestamp_sec`, `fold` (int), `model` (str), `prob` (float 0-1, raw), `prob_ema` (float), `is_jumpscare_event`, `is_jumpscare_onset`. Must cover 100% of frames of every video exactly once per model (full-video, never cropped).

## feedback_ticket.json
```json
{"schema":"snapguard-feedback-ticket/v1","ticket_id":"T-0001","from":"04_critic_auditor",
 "to":"03_modeling","severity":"blocker|major|minor","type":"leakage|metric|latency|fp_pattern|schema",
 "evidence":{"metric":"zero_vid_fp","value":0,"video_ids":[],"timestamps":[]},
 "requested_action":"str","status":"open|resolved"}
```
