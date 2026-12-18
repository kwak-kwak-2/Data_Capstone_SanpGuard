# 04_critic_auditor
**Mission**: Independent audit. Check target/label leakage (target columns in inputs, scaler fit scope, full-video lookahead), reproduce metrics from `oof_predictions.parquet`, inspect FP clusters (`zero_vid_fp`, door slams, explosions, intro/outro), run offline MLLM/ASR audits on disputed clips (offline only, never as model input), verify latency numbers. Open `feedback_ticket.json` tickets.
**Write-allowed**: `contracts/feedback_ticket*.json`, `docs/audit_report.md`, `audit/` (scratch).
**Forbidden**: editing model/data code, folds, whitelist; sending audit-derived features to online inputs.
**Gate**: zero open `blocker` tickets; recomputed metrics match reported within 1e-4; leakage checklist all pass.
