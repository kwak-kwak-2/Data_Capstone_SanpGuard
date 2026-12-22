"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn
PAST_STEPS = 40
FUTURE_STEPS = 8  # <= 8 steps (4.0s buffer B)
MAX_FUTURE_STEPS = 8
AUD_PROJ_DIM = 32
VID_PROJ_DIM = 24
CROSS_PROJ_DIM = 24
HIDDEN_DIM = 64
NUM_LAYERS = 2
FUSION_DIM = 96
DROPOUT = 0.35


class CausalTemporalAttentionPool(nn.Module):
    """Learned attention pooling over causal forward GRU states [t - P, ..., t]."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(h_seq), dim=1)
        return torch.sum(h_seq * weights, dim=1)


class BiGRUSurpriseMT(nn.Module):
    """Stream-aware 2-layer buffer-bounded BiGRU with multi-task dual heads.

    Input channels are ordered as:
      [audio_stream (n_aud), video_stream (n_vid), cross_stream (n_cross)]
    where surprise_aud -> audio_stream, surprise_vis -> video_stream,
    surprise_joint -> cross_stream.
    """

    def __init__(
        self,
        n_aud: int = 20,
        n_vid: int = 12,
        n_cross: int = 14,
        past_steps: int = PAST_STEPS,
        future_steps: int = FUTURE_STEPS,
        aud_proj_dim: int = AUD_PROJ_DIM,
        vid_proj_dim: int = VID_PROJ_DIM,
        cross_proj_dim: int = CROSS_PROJ_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        fusion_dim: int = FUSION_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if future_steps < 0 or future_steps > MAX_FUTURE_STEPS:
            raise ValueError(
                f"future_steps={future_steps} violates buffer B constraint (0..{MAX_FUTURE_STEPS})"
            )
        self.n_aud = int(n_aud)
        self.n_vid = int(n_vid)
        self.n_cross = int(n_cross)
        self.input_dim = self.n_aud + self.n_vid + self.n_cross
        self.past_steps = int(past_steps)
        self.future_steps = int(future_steps)
        self.window_len = self.past_steps + 1 + self.future_steps
        self.proj_dim = int(aud_proj_dim + vid_proj_dim + cross_proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        # Modality-specific projections routing surprise_aud / surprise_vis / surprise_joint
        self.aud_proj = nn.Sequential(
            nn.Linear(self.n_aud, aud_proj_dim),
            nn.LayerNorm(aud_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vid_proj = nn.Sequential(
            nn.Linear(self.n_vid, vid_proj_dim),
            nn.LayerNorm(vid_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_proj = nn.Sequential(
            nn.Linear(self.n_cross, cross_proj_dim),
            nn.LayerNorm(cross_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.post_concat_norm = nn.LayerNorm(self.proj_dim)

        gru_dropout = dropout if self.num_layers > 1 else 0.0

        # Forward 2-layer GRU: strictly [t - past_steps, ..., t]
        self.fwd_gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=False,
        )
        self.fwd_attn = CausalTemporalAttentionPool(self.hidden_dim)

        # Backward 2-layer GRU: strictly [t + future_steps, ..., t] (reversed future buffer)
        self.bwd_gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=False,
        )

        fused_in_dim = self.hidden_dim * 4 + self.proj_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_in_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        head_in = fusion_dim // 2
        self.event_head = nn.Linear(head_in, 1)
        self.onset_head = nn.Linear(head_in, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name and param.ndim == 1:
                nn.init.zeros_(param)
        nn.init.constant_(self.event_head.bias, -2.5)
        nn.init.constant_(self.onset_head.bias, -3.5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, L, D), got shape {tuple(x.shape)}")
        if x.shape[1] != self.window_len or x.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected shape (B, {self.window_len}, {self.input_dim}), got {tuple(x.shape)}"
            )

        x_aud = x[:, :, : self.n_aud]
        x_vid = x[:, :, self.n_aud : self.n_aud + self.n_vid]
        x_cross = x[:, :, self.n_aud + self.n_vid :]

        x_proj = self.post_concat_norm(
            torch.cat([self.aud_proj(x_aud), self.vid_proj(x_vid), self.cross_proj(x_cross)], dim=-1)
        )

        # Forward branch: strictly [0 .. past_steps]
        x_fwd = x_proj[:, : self.past_steps + 1, :]
        fwd_out, _ = self.fwd_gru(x_fwd)
        h_fwd_t = fwd_out[:, -1, :]
        h_fwd_ctx = self.fwd_attn(fwd_out)

        # Backward branch: strictly [past_steps .. past_steps + future_steps] reversed
        x_bwd_rev = torch.flip(x_proj[:, self.past_steps :, :], dims=[1])
        bwd_out, _ = self.bwd_gru(x_bwd_rev)
        h_bwd_t = bwd_out[:, -1, :]
        h_bwd_max = torch.max(bwd_out, dim=1).values

        x_curr = x_proj[:, self.past_steps, :]
        fused = torch.cat([h_fwd_t, h_fwd_ctx, h_bwd_t, h_bwd_max, x_curr], dim=-1)
        feat = self.fusion(fused)

        logit_event = self.event_head(feat).squeeze(-1)
        logit_onset = self.onset_head(feat).squeeze(-1)
        return logit_event, logit_onset

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
