# 02_feature_semantic
**Mission**: (1) Track B-1: Self-Supervised Surprise Residual (3D) per fold, trained on train-fold frames only. (2) Track B-2: 50-video PoC then 250-video extraction of Chrome-lightweight features via `src/extract_precursor_features.py` (YAMNet/AST audio events, Silero VAD 2D, OpenCV zoom/cut, MediaPipe face, MobileNetV3-Small/CLIP semantics). Measure CPU per-frame latency of every extractor.
**Write-allowed**: `src/extract_precursor_features.py`, `src/surprise.py`, `data/precursor_features/`, `contracts/surprise_fold*.parquet`, `data/trainGPU_v2_semantic.csv`.
**Forbidden**: YouTube heatmaps, comment timestamps, online MLLM/ASR embeddings as inputs; keeping raw media; editing split/whitelist contracts.
**Gate**: PoC shows measurable gain vs 42D baseline on the same folds; summed extractor CPU latency fits E2E <= 180 ms budget; Zero-Storage verified (no media files remain).
