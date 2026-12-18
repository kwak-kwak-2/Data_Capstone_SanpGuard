# SWARM_CONTRACT.md (READ-ONLY global spec for all agents)

## 1. Final Spec
- **Paradigm**: Lookahead-Buffered Real-Time Detection. Player buffers B = 3-5 s ahead of playback. The model detects the scare at the buffer frontier (t_play + B) and schedules mitigation (audio peak limiter, local blur, cue) 2-3 s before the user's playhead reaches t_scare.
- **Context**: Bidirectional context is allowed ONLY inside the buffer B. Full-video future lookahead and full-video global scaling are FORBIDDEN.
- **Impact features are mandatory inputs**: `rms_surge`, `hf_scream`, `bass_punch`, `visual_shock`, `abs_darkness_deriv`, `attack_accel`, `flow_deriv`.
- **DL preprocessing**: `log1p` on `log1p_skew_cols`, then `RobustScaler` fit strictly on each fold's Train split, clip to [-5.0, 5.0].
- **Split policy**: `contracts/fold_splits.json` (StratifiedGroupKFold, 5 folds, seed 42, locked). Never re-split.
  - Train fold ONLY: +-1 min crops `[t_scare-60s, t_scare+60s]` around onsets + 10-20% Hard Negative 1-min crops (outside +-1 min and from the 110 zero-JS videos).
  - Val/Test: NEVER crop. Evaluate on 100% full-video timelines.
- **Loss**: Focal Loss + Hard Negative penalty (no large `pos_weight`).
- **Post-processing**: EMA smoothing + `scipy.signal.find_peaks` (`prominence` + `distance` = 12-16 steps = 6-8 s cooldown).
- **Event matching window**: `[t_scare - 1.5 s, t_scare + 2.0 s]`, 1:1 greedy.
- **Runtime target**: Chrome Extension (CPU/WASM only, no GPU). E2E 1-step latency <= 180 ms; pure model forward <= 30-50 ms (budget 500 ms at 2 FPS).
- **Mandatory metrics**: Event F1, Precision/Recall, Window/Onset PR-AUC and AUROC, FA/hr, FA/10min, `zero_vid_fp` (FP count on the 110 zero-JS videos), CPU latency (ms/frame).

## 2. Data
- `data/trainGPU_v2.csv`: 284,081 x 48. Columns: `[video_id, timestamp_sec]` (2) + 42 input features + 4 targets (strictly last): `is_jumpscare`, `is_jumpscare_onset`, `is_jumpscare_post`, `is_jumpscare_event`.
- `is_jumpscare_event` = 1 within `[t_scare-0.5 s, t_scare+1.5 s]` (primary target for the new paradigm).
- Select columns by NAME via `contracts/feature_whitelist.json`. **Positional `iloc` slicing is forbidden.**

## 3. Baseline and Exit Gate
- LightGBM baselines (5-fold OOF, old cooldown 4 s / tol 1.5 s protocol): Causal Event F1 = 0.3365; Lookahead +0.5 s Event F1 = 0.3636, FA/10min = 1.01.
- **Exit Gate (all required)**: Event F1 >= 0.50, FA/10min <= 0.50, CPU E2E <= 180 ms, model forward <= 30 ms.

## 4. Feature Boundaries
- **Allowed online inputs**: 42D (`trainGPU_v2.csv`) + Self-Supervised Surprise Residual (3D) + Silero VAD (2D) + Chrome-lightweight backbones (YAMNet / MobileNetV3-Small / OpenCV zoom-cut / MediaPipe face).
- **Forbidden online inputs**: YouTube heatmaps, comment timestamps, online MLLM/ASR embeddings (offline Critic audit only).
- **Serving-layer separation**: user context (volume, headphones, night mode, sensitivity) belongs ONLY to Phase 2 dynamic thresholds and the 4-stage HCI FSM, never to model inputs.

## 5. Hard Rules
1. Zero-Storage: no raw media kept; temp downloads deleted in `finally:`.
2. No test-fold statistics in any fit (scaler, thresholds, peak params tuned on train-fold OOF only).
3. Each agent writes only to its allowed paths (see `agents/`). Cross-agent communication via `contracts/` artifacts and `feedback_ticket.json`.
