# agent.md - SnapGuard V5 global agent rules

Authoritative spec: `SWARM_CONTRACT.md`. This file is a short pointer; if they ever differ, `SWARM_CONTRACT.md` wins.

- **Paradigm**: Lookahead-Buffered Real-Time Detection (buffer B = 3-5 s; detect the scare at the buffer frontier, mitigate 2-3 s before playback reaches it).
- **Context**: bidirectional only inside buffer B; no full-video future lookahead, no full-video global scaling. Keep all impact features (`rms_surge`, `hf_scream`, `bass_punch`, `visual_shock`, `abs_darkness_deriv`, `attack_accel`, `flow_deriv`).
- **Data**: `data/trainGPU_v2.csv` (48 cols; 42 inputs + 4 targets strictly last). Select by name via `contracts/feature_whitelist.json`; never `iloc`.
- **Splits**: `contracts/fold_splits.json` (locked). Train: +-1 min crops + 10-20% Hard Negatives. Val/Test: 100% full video, never cropped.
- **Preprocessing**: `log1p` on `log1p_skew_cols`, per-fold-Train `RobustScaler`, clip [-5, 5].
- **Loss/post**: Focal + Hard Negative penalty; EMA + `find_peaks` (12-16 step distance); match window `[t_scare-1.5s, t_scare+2.0s]`.
- **Runtime**: Chrome extension CPU/WASM; E2E <= 180 ms, model <= 30-50 ms.
- **Zero-Storage**: never keep raw media; delete temp downloads in `finally:`.
- **Exit Gate**: Event F1 >= 0.50, FA/10min <= 0.50, CPU E2E <= 180 ms, model <= 30 ms.
