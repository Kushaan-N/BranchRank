"""DINO-WM-style latent predictor.

Input per frame i of a window of H frames: the frame's 256 patch features z_i, the measured qpos_i and the action a_i
applied after frame i. Action and qpos are embedded to small vectors and concatenated to every patch token (as in
DINO-WM), projected to the model width, and processed by a ViT with a frame-causal mask (tokens of frame i attend to
frames <= i). Outputs, for every frame i: the next frame's patch features z_{i+1}, and its qpos_{i+1}.

The qpos head is an addition the spec does not mention: open-loop 10-step rollouts (Stage 4) need future qpos as
input, and feeding the simulator's true future qpos would leak the action's outcome into the model. It is trained
jointly (model.qpos_loss_weight) and is identical across all 12 runs.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.H, self.P, self.D = int(m["history"]), int(m["n_patches"]), int(m["feat_dim"])
        self.width = int(m.get("width") or self.D)
        self.act_emb = nn.Linear(14, int(m["action_emb_dim"]))
        self.qpos_emb = nn.Linear(14, int(m["proprio_emb_dim"]))
        self.inp = nn.Linear(self.D + int(m["action_emb_dim"]) + int(m["proprio_emb_dim"]), self.width)
        self.pos = nn.Parameter(torch.zeros(1, self.H * self.P, self.width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(self.width, int(m["heads"]), int(m["mlp_dim"]), float(m["dropout"]),
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, int(m["depth"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(self.width)
        self.out_z = nn.Linear(self.width, self.D)
        self.out_q = nn.Linear(self.width, 14)
        frame = torch.arange(self.H).repeat_interleave(self.P)
        mask = torch.zeros(self.H * self.P, self.H * self.P)
        mask[frame[:, None] < frame[None, :]] = float("-inf")
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, z: torch.Tensor, qpos: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, h, P, D), qpos (B, h, 14), act (B, h, 14), h <= H; normalised qpos / action.
        Returns z_next (B, h, P, D) and qpos_next (B, h, 14)."""
        B, h = z.shape[:2]
        a = self.act_emb(act)[:, :, None].expand(-1, -1, self.P, -1)
        q = self.qpos_emb(qpos)[:, :, None].expand(-1, -1, self.P, -1)
        x = self.inp(torch.cat([z, a, q], -1)).reshape(B, h * self.P, self.width)
        n = h * self.P
        x = x + self.pos[:, -n:]                       # windows shorter than H use the last positions
        x = self.norm(self.blocks(x, mask=self.mask[-n:, -n:]))
        x = x.reshape(B, h, self.P, self.width)
        return self.out_z(x), self.out_q(x.mean(2))

    @torch.no_grad()
    def rollout(self, hist_z: torch.Tensor, hist_q: torch.Tensor, hist_a: torch.Tensor,
                actions: torch.Tensor) -> torch.Tensor:
        """Open-loop rollout on the model's own predictions.
        hist_z (B, H, P, D), hist_q (B, H, 14): the last H true frames / qpos, ending at the start state.
        hist_a (B, H-1, 14): the actions taken after the first H-1 history frames.
        actions (B, T, 14): the sequence to imagine, starting at the start state.
        Returns predicted features (B, T, P, D) for steps 1..T."""
        zs, qs = list(hist_z.unbind(1)), list(hist_q.unbind(1))
        acts = list(hist_a.unbind(1))
        preds = []
        for t in range(actions.shape[1]):
            acts.append(actions[:, t])
            z = torch.stack(zs[-self.H:], 1); q = torch.stack(qs[-self.H:], 1); a = torch.stack(acts[-self.H:], 1)
            zn, qn = self(z, q, a)
            zs.append(zn[:, -1]); qs.append(qn[:, -1]); preds.append(zn[:, -1])
        return torch.stack(preds, 1)
