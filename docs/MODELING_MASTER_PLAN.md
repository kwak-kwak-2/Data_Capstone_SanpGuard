# SnapGuard MODELING MASTER PLAN (Lookahead-Buffered Real-Time Detection)

Authoritative spec: `SWARM_CONTRACT.md`. Data: `data/trainGPU_v2.csv` (48 cols). Folds: `contracts/fold_splits.json`.

## Phase 0 - Done (CPU machine)
250-video corpus, 229 labeled scares (140 videos with JS / 110 zero-JS), 18D physical features, Level-1 15D, new 9D meta/desync features, `is_jumpscare_event` target, locked folds, LightGBM baselines (Causal F1 0.3365; Lookahead +0.5 s F1 0.3636, FA/10min 1.01).

## Track A - 42D ladder (agent 01 + 03)
1. Sampling/preprocessing: Train +-1 min crops + 10-20% Hard Negatives; Val/Test full videos; per-fold log1p + RobustScaler + clip.
2. A0 LightGBM re-baseline under the new protocol (event target, find_peaks, window [-1.5, +2.0]).
3. A1 Dual-Stream TCN + gated fusion (buffer-bidirectional within B = 3-5 s).
4. A2 BiGRU / light Transformer, multi-task (`event` + `onset`).
5. Report all mandatory metrics, CPU latency per model.

## Track B-1 - Surprise 3D (agent 02 + 03)
Self-supervised predictor residual (`surprise_aud`, `surprise_vis`, `surprise_joint`) trained on train-fold frames only; add to best Track A model; ablate.

## Track B-2 - Semantic PoC and CPU latency gate (agent 02)
50-video PoC (30 JS + 20 zero-JS) with Silero VAD 2D, YAMNet, OpenCV zoom/cut, MediaPipe face, MobileNetV3-Small. Gate: gain over Track A and total extractor CPU latency within E2E <= 180 ms. Offline MLLM/ASR only in Critic audit.

## Final - 250-video run (agent 02 + 03 + 04)
Extract on all 250 videos (resumable), retrain on 5 folds, Critic audit, final report `docs/final_report.md`.
Exit Gate: Event F1 >= 0.50, FA/10min <= 0.50, CPU E2E <= 180 ms, model <= 30 ms.

## Phase 2 - ONNX / HCI (agent 05, conditional)
ONNX/WASM export, dynamic thresholds from user context, 4-stage FSM, browser parity and latency tests.

## Roles
`agents/00_orchestrator.md`, `01_data_crop.md`, `02_feature_semantic.md`, `03_modeling.md`, `04_critic_auditor.md`, `05_serving_onnx.md`.
