"""M4_Final: 3-Stream Semantic + Surprise Buffer-Bounded 2-Layer BiGRU with
Concept-Axis Contrastive Alignment Head (training-only, 0 ms inference overhead).

Architecture guarantees:
- Strictly online inputs: 43D base + 3D Surprise + 22D online semantic + 32D YAMNet PCA
  + 32D MobileNetV3 PCA = 132D (Audio 66D / Video 50D / Cross 16D).
- ZERO OpenCLIP / concept_targets inputs at any time.
- Forward 2-layer GRU runs causally over [t - 40, ..., t] (41 steps).
- Backward 2-layer GRU runs ONLY over [t + 8, ..., t] reversed (9 steps = 4.0s buffer B).
- Concept projection head `concept_proj_head(z_t)` is ONLY executed when
  `return_concept_proj=True` during training; skipped during inference (0 ms overhead).
"""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_FUTURE_STEPS = 8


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


class M4FinalNet(nn.Module):
    """3-Stream Modality-Gated Buffer-Bounded BiGRU + Multi-Task + Concept Alignment."""

    def __init__(
        self,
        n_aud: int = 66,
        n_vid: int = 50,
        n_cross: int = 16,
        past_steps: int = 40,
        future_steps: int = 8,
        aud_proj_dim: int = 48,
        vid_proj_dim: int = 32,
        cross_proj_dim: int = 24,
        hidden_dim: int = 64,
        num_layers: int = 2,
        fusion_dim: int = 128,
        concept_dim: int = 10,
        dropout: float = 0.35,
        use_cross_gating: bool = False,
        modality_dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        if future_steps < 0 or future_steps > MAX_FUTURE_STEPS:
            raise ValueError(
                f"future_steps={future_steps} violates buffer B constraint (0..{MAX_FUTURE_STEPS})"
            )
        if past_steps < 0:
            raise ValueError(f"past_steps must be >= 0, got {past_steps}")

        self.n_aud = int(n_aud)
        self.n_vid = int(n_vid)
        self.n_cross = int(n_cross)
        self.input_dim = self.n_aud + self.n_vid + self.n_cross
        self.past_steps = int(past_steps)
        self.future_steps = int(future_steps)
        self.window_len = self.past_steps + 1 + self.future_steps
        self.aud_proj_dim = int(aud_proj_dim)
        self.vid_proj_dim = int(vid_proj_dim)
        self.cross_proj_dim = int(cross_proj_dim)
        self.proj_dim = self.aud_proj_dim + self.vid_proj_dim + self.cross_proj_dim
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.concept_dim = int(concept_dim)
        self.use_cross_gating = bool(use_cross_gating)
        self.modality_dropout_p = float(modality_dropout_p)

        # Modality-specific projections
        self.aud_proj = nn.Sequential(
            nn.Linear(self.n_aud, self.aud_proj_dim),
            nn.LayerNorm(self.aud_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vid_proj = nn.Sequential(
            nn.Linear(self.n_vid, self.vid_proj_dim),
            nn.LayerNorm(self.vid_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_proj = nn.Sequential(
            nn.Linear(self.n_cross, self.cross_proj_dim),
            nn.LayerNorm(self.cross_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Cross-modal soft gating (dynamically weights Audio / Video / Cross streams per frame)
        self.modality_gate = nn.Sequential(
            nn.Linear(self.proj_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        if self.use_cross_gating:
            # Direction A: Lightweight Sigmoid Cross-Modal Gating (A*sigmoid(v2a(V)), V*sigmoid(a2v(A)))
            self.v2a_gate = nn.Linear(self.vid_proj_dim, self.aud_proj_dim)
            self.a2v_gate = nn.Linear(self.aud_proj_dim, self.vid_proj_dim)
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

        # Backward 2-layer GRU: strictly [t + future_steps, ..., t] reversed
        self.bwd_gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=False,
        )

        fused_in_dim = self.hidden_dim * 4 + self.proj_dim
        self.z_dim = fusion_dim // 2
        self.fusion = nn.Sequential(
            nn.Linear(fused_in_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, self.z_dim),
            nn.LayerNorm(self.z_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Primary & auxiliary detection heads
        self.event_head = nn.Linear(self.z_dim, 1)
        self.onset_head = nn.Linear(self.z_dim, 1)

        # Training-only Concept-Axis alignment projection head (NEVER executed at inference)
        self.concept_proj_head = nn.Sequential(
            nn.Linear(self.z_dim, self.z_dim),
            nn.GELU(),
            nn.Linear(self.z_dim, self.concept_dim),
        )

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

    def forward(
        self,
        x: torch.Tensor,
        return_concept_proj: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, L, D), got shape {tuple(x.shape)}")
        if x.shape[1] != self.window_len or x.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected shape (B, {self.window_len}, {self.input_dim}), got {tuple(x.shape)}"
            )

        x_aud = x[:, :, : self.n_aud]
        x_vid = x[:, :, self.n_aud : self.n_aud + self.n_vid]
        x_cross = x[:, :, self.n_aud + self.n_vid :]

        h_aud = self.aud_proj(x_aud)
        h_vid = self.vid_proj(x_vid)
        h_cross = self.cross_proj(x_cross)

        # Direction A: Train-only Modality Dropout (prevents audio-only spike over-reliance)
        if self.training and self.modality_dropout_p > 0.0:
            B = h_aud.shape[0]
            u = torch.rand((B, 1, 1), device=h_aud.device)
            half_p = 0.5 * self.modality_dropout_p
            drop_aud = (u < half_p).to(h_aud.dtype)
            drop_vid = ((u >= half_p) & (u < self.modality_dropout_p)).to(h_vid.dtype)
            h_aud = h_aud * (1.0 - drop_aud)
            h_vid = h_vid * (1.0 - drop_vid)

        if self.use_cross_gating:
            a_gated = h_aud * torch.sigmoid(self.v2a_gate(h_vid))
            v_gated = h_vid * torch.sigmoid(self.a2v_gate(h_aud))
            x_proj = self.post_concat_norm(torch.cat([a_gated, v_gated, h_cross], dim=-1))
        else:
            h_cat = torch.cat([h_aud, h_vid, h_cross], dim=-1)
            gates = torch.sigmoid(self.modality_gate(h_cat)) * 2.0  # centered around 1.0
            g_aud = gates[:, :, 0:1]
            g_vid = gates[:, :, 1:2]
            g_cross = gates[:, :, 2:3]
            x_proj = self.post_concat_norm(
                torch.cat([h_aud * g_aud, h_vid * g_vid, h_cross * g_cross], dim=-1)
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
        z_t = self.fusion(fused)

        logit_event = self.event_head(z_t).squeeze(-1)
        logit_onset = self.onset_head(z_t).squeeze(-1)

        if return_concept_proj:
            c_proj = self.concept_proj_head(z_t)
            return logit_event, logit_onset, c_proj
        return logit_event, logit_onset

    def count_parameters(self, include_concept_head: bool = False) -> int:
        total = 0
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if not include_concept_head and name.startswith("concept_proj_head."):
                continue
            total += p.numel()
        return total


class ConceptContrastiveAlignmentLoss(nn.Module):
    """Cosine + In-Batch InfoNCE alignment between proj(z_t) and offline concept_0..9."""

    def __init__(self, temperature: float = 0.20) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z_proj: torch.Tensor, concept_targets: torch.Tensor) -> torch.Tensor:
        # z_proj, concept_targets: (B, C)
        p_hat = F.normalize(z_proj, dim=-1, eps=1e-6)
        c_hat = F.normalize(concept_targets.to(dtype=z_proj.dtype, device=z_proj.device), dim=-1, eps=1e-6)

        # Direct sample-wise cosine alignment
        cos_loss = (1.0 - torch.sum(p_hat * c_hat, dim=-1)).mean()

        # In-batch symmetric InfoNCE contrastive alignment
        logits = torch.matmul(p_hat, c_hat.transpose(0, 1)) / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        nce_p2c = F.cross_entropy(logits, labels)
        nce_c2p = F.cross_entropy(logits.transpose(0, 1), labels)
        infonce_loss = 0.5 * (nce_p2c + nce_c2p)

        return 0.5 * cos_loss + 0.5 * infonce_loss
