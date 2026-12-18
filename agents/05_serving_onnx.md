# 05_serving_onnx (Phase 2, conditional on passing the Exit Gate)
**Mission**: Export the best model to ONNX (WASM/CPU-friendly, INT8 if accuracy holds), port preprocessing (log1p, RobustScaler params, clip) and post-processing (EMA, peak, cooldown) to JS-compatible form, implement dynamic thresholds and the 4-stage HCI FSM (idle -> alert -> mitigate -> recover) driven by user context (volume, headphones, night mode, sensitivity). User context is NEVER a model input.
**Write-allowed**: `serving/`, `outputs/onnx/`, `docs/serving_report.md`.
**Forbidden**: retraining, changing features/folds, adding GPU-only ops.
**Gate**: ONNX vs PyTorch max abs diff <= 1e-3; browser/WASM E2E 1-step latency <= 180 ms, model forward <= 30 ms; parity test on >= 5 full videos.
