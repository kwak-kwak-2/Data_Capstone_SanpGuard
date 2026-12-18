# 03_modeling
**Mission**: Track A ladder on 42D: LightGBM re-baseline -> Dual-Stream (audio/video) TCN with gated fusion -> buffer-bidirectional GRU / light Transformer. Target `is_jumpscare_event` (+ `is_jumpscare_onset` multi-task head). Loss = Focal + Hard Negative penalty. Post-process: EMA + `find_peaks` (distance 12-16 steps). Evaluate 5-fold OOF on FULL videos with match window `[t_scare-1.5, t_scare+2.0]`. Then retrain with B-1/B-2 features. Model forward must stay <= 30-50 ms on CPU.
**Write-allowed**: `src/train_*.py`, `src/models/`, `src/loss.py`, `src/postprocess.py`, `src/eval_events.py`, `outputs/`, `contracts/oof_predictions*.parquet`, `docs/modeling_report_dl.md`.
**Forbidden**: altering folds; fitting anything on Val data; cropping Val/Test; tuning peak params on Val (tune on train-fold OOF only); using `iloc` slicing for features.
**Gate**: OOF covers 100% frames once per model; report all mandatory metrics; Exit Gate: Event F1 >= 0.50, FA/10min <= 0.50.
