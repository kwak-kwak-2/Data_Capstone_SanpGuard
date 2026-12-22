"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
HIST_STEPS = 20  # 10.0s at 2 FPS
HIDDEN_DIM = 64


class CausalSurpriseGRU(nn.Module):
    """1-layer causal GRU predicting step-t features from past 20 steps."""

    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_dim, in_dim)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        # x_hist: (B, L, D), strictly causal sequence up to t-1
        out, _ = self.gru(x_hist)
        return self.head(out)


@torch.no_grad()
def predict_video_causal_20step(
    model: CausalSurpriseGRU,
    arr: np.ndarray,
    device: torch.device,
    hist_steps: int = HIST_STEPS,
    batch_size: int = 2048,
) -> np.ndarray:
    """Strictly causal 20-step-window prediction for every step t in [0..T-1].

    For step t, input is strictly arr[max(0, t-hist_steps) : t] left-padded with zeros to length hist_steps.
    """
    T, D = arr.shape
    preds = np.zeros((T, D), dtype=np.float32)
    if T <= 1:
        return preds

    # Build sliding windows using zero-padded prefix: padded[t : t + hist_steps] == arr[t-hist_steps : t]
    padded = np.zeros((T + hist_steps, D), dtype=np.float32)
    padded[hist_steps:] = arr
    # Indices t = 1..T-1 (step t=0 has no prior history -> residual set to 0)
    # Using numpy stride_tricks for zero-copy views
    stride_t, stride_d = padded.strides
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(T, hist_steps, D),
        strides=(stride_t, stride_t, stride_d),
    )

    model.eval()
    for b0 in range(1, T, batch_size):
        b1 = min(T, b0 + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(windows[b0:b1])).to(device)
        out = model(xb)[:, -1, :]  # prediction for step t from [t-20 .. t-1]
        preds[b0:b1] = out.cpu().numpy()

    # Step 0 has no prior steps; set pred[0] = arr[0] so residual at t=0 is 0.0
    preds[0] = arr[0]
    return preds
