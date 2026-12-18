# 01_data_crop
**Mission**: Build leak-free training/eval datasets from `data/trainGPU_v2.csv` and `contracts/fold_splits.json`: (a) Train-fold +-1 min crops around onsets, (b) 10-20% Hard Negative 1-min crops (outside +-1 min and from zero-JS videos, ranked by `rms_surge`, `hf_scream`, `visual_shock`, `abs_darkness_deriv`, 6 s NMS), (c) untouched full-video Val/Test timelines, (d) per-fold `log1p` + RobustScaler (fit on Train split only) + clip [-5, 5] -> `contracts/feature_spec.json`.
**Write-allowed**: `src/sampling.py`, `src/preprocess.py`, `cache/`, `contracts/feature_spec*.json`.
**Forbidden**: modifying `data/*.csv`, `fold_splits.json`, `feature_whitelist.json`; cropping Val/Test; positional `iloc` column slicing.
**Gate**: unit test proves Val frames == 100% of the video frames; Hard Negative share within 10-20% of train samples; scaler fit touches only train video_ids; 0 NaN/Inf after transform.
