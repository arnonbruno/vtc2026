# -*- coding: utf-8 -*-
"""
HorizonTransformer (drop-in replacement)

- Parallel Transformer encoder over (past_context + future_horizon) window
- Heads:
    torque  : tanh → [-0.95, 0.95] (physics scales by max_pos_tq)
    gear    : Gumbel-Softmax + Straight-Through Estimator (STE)
    brake   : sigmoid ∈ [0,1]
- Deterministic evaluation: Gumbel noise is applied only in training mode.
- Vehicle params:
    • If vehicle_phys_params is provided, use it.
    • Otherwise, load from config/config.json (with absolute-path fallback).

This file is compatible with:
  • main.py (trainer): expects model.gear_neg_limits and model.max_pos_tq
  • utils.py physics  : simulate_horizon_soft / simulate_one_step_soft
  • PIML_RHC controller wrapper: constructs model without vehicle_phys_params
"""

import math
import json
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- config fallback loader ----------------------------- #
def _load_vehicle_phys_params_from_config() -> Dict:
    """
    Attempt to load vehicle_physical_params from config.
    Order: ENV/absolute path used in repo -> relative config/config.json
    """
    # 1) Absolute path used in your repo (kept for backward-compat)
    abs_path = "/home/bruno/Documents/light-of-aman/Thesis/Python/project/config/config.json"
    rel_path = "config/config.json"
    cfg = None
    for p in (abs_path, rel_path):
        try:
            with open(p, "r") as f:
                cfg = json.load(f)
                break
        except Exception:
            cfg = None
    if not isinstance(cfg, dict):
        raise FileNotFoundError(
            "Could not load config.json for vehicle parameters. "
            "Pass `vehicle_phys_params` to HorizonTransformer(...) or ensure config/config.json exists."
        )
    vp = cfg.get("vehicle_physical_params", {})
    if not vp:
        raise KeyError("`vehicle_physical_params` missing in loaded config.json.")
    return vp


# ----------------------------- positional encoding ----------------------------- #
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)                     # [L, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)                             # [L, 1, D]
        pe[:, 0, 0::2] = torch.sin(position * div_term)                   # even
        pe[:, 0, 1::2] = torch.cos(position * div_term)                   # odd
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
        x = x + self.pe[:x.size(1)].squeeze(1)  # broadcast [L, D]
        return self.dropout(x)


# ----------------------------- main model ----------------------------- #
class HorizonTransformer(nn.Module):
    def __init__(
        self,
        *,
        num_gears: int = 15,
        input_dim: int = 9,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,   # kept for signature compatibility (unused)
        dropout: float = 0.1,
        future_horizon: int = 60,
        past_context: int = 10,
        model_architecture: str = "parallel",
        vehicle_phys_params: Optional[Dict] = None
    ):
        """
        Parameters
        ----------
        num_gears : number of discrete gears (must match physics/config)
        input_dim : feature dimension per timestep (default 9 per your pipeline)
        d_model   : transformer embedding dim
        nhead     : attention heads
        num_encoder_layers : transformer encoder depth
        num_decoder_layers : (unused; kept to avoid breaking external code)
        dropout   : dropout in PE and encoder
        future_horizon : number of future steps to predict
        past_context   : number of past steps in input window
        model_architecture : only 'parallel' supported
        vehicle_phys_params : optional dict with keys:
            - 'gear_neg_limits' (list of length num_gears)
            - 'max_pos_tq' (float)
            If None, loads from config/config.json (or absolute fallback).
        """
        super().__init__()

        if model_architecture != "parallel":
            raise NotImplementedError(f"Model architecture '{model_architecture}' is not supported. Use 'parallel'.")

        self.num_gears = int(num_gears)
        self.future_horizon = int(future_horizon)
        self.past_context = int(past_context)
        self.d_model = int(d_model)

        # ---- embeddings & encoder
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(inplace=True)
        )
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        # ---- heads
        self.fc_torque = nn.Linear(d_model, 1)
        self.fc_gear_logits = nn.Linear(d_model, self.num_gears)
        self.fc_brake = nn.Linear(d_model, 1)

        self._init_heads()

        # ---- vehicle physics params (for downstream physics)
        if vehicle_phys_params is None:
            vehicle_phys_params = _load_vehicle_phys_params_from_config()

        # gear_neg_limits: shape [num_gears]
        gnl = vehicle_phys_params.get("gear_neg_limits", None)
        if not isinstance(gnl, (list, tuple)) or len(gnl) != self.num_gears:
            raise ValueError(
                f"`gear_neg_limits` must be a list of length {self.num_gears}; got {type(gnl)} with len={0 if gnl is None else len(gnl)}"
            )
        self.gear_neg_limits = nn.Parameter(torch.tensor(gnl, dtype=torch.float32), requires_grad=False)

        # max_pos_tq: scalar float
        mpt = float(vehicle_phys_params.get("max_pos_tq", 2600.0))
        self.max_pos_tq = mpt

    # ----------------------------- init helpers ----------------------------- #
    def _init_heads(self) -> None:
        # torque: slight positive bias to avoid collapse
        nn.init.xavier_uniform_(self.fc_torque.weight)
        nn.init.zeros_(self.fc_torque.bias)
        with torch.no_grad():
            self.fc_torque.bias += 0.2

        # gear logits: standard Xavier
        nn.init.xavier_uniform_(self.fc_gear_logits.weight)
        nn.init.zeros_(self.fc_gear_logits.bias)

        # brake: negative bias (discourage braking as default)
        nn.init.xavier_uniform_(self.fc_brake.weight)
        nn.init.zeros_(self.fc_brake.bias)
        with torch.no_grad():
            self.fc_brake.bias -= 5.0

    # ----------------------------- core forward ----------------------------- #
    def _forward_parallel(self, x: torch.Tensor, tau: float) -> tuple:
        """
        x  : [B, L, F] normalized window (past+future)
        tau: Gumbel temperature (float > 0)
        returns:
            raw_torque      [B, H, 1] in [-0.95, 0.95]
            gear_probs_soft [B, H, G]
            gear_probs_hard [B, H, G] (STE for physics)
            brake_signal    [B, H, 1] in [0, 1]
        """
        device = self.fc_torque.weight.device
        x = x.to(device)

        B, total_len, _ = x.shape
        if total_len < self.past_context + self.future_horizon:
            raise ValueError(
                f"Input length {total_len} < past_context+future_horizon "
                f"({self.past_context}+{self.future_horizon})"
            )

        # embed + PE + encoder
        x_embed = self.input_embed(x)                  # [B, L, D]
        x_pe = self.pos_encoding(x_embed)              # [B, L, D]
        enc = self.transformer_encoder(x_pe)           # [B, L, D]

        # slice to future horizon
        future_start = self.past_context
        hid = enc[:, future_start:future_start + self.future_horizon, :]   # [B, H, D]

        # heads
        raw_torque = 0.95 * torch.tanh(self.fc_torque(hid))                # [B, H, 1]
        brake_signal = torch.sigmoid(self.fc_brake(hid))                   # [B, H, 1]

        # ---- gears: Gumbel-Softmax + STE
        logits = self.fc_gear_logits(hid)                                  # [B, H, G]
        logits_2d = logits.reshape(-1, self.num_gears)                     # [B*H, G]

        # numerical stability: run the softmax machinery in fp32
        logits_fp32 = logits_2d.float().clamp(-40.0, 40.0)                 # [B*H, G]

        if self.training:
            # training: add Gumbel noise
            eps = 1e-8
            u = torch.rand_like(logits_fp32)
            gumbel = -torch.log(-torch.log(u + eps) + eps)
            y_soft = F.softmax((logits_fp32 + gumbel) / max(tau, 1e-4), dim=-1)
        else:
            # eval: deterministic softmax
            y_soft = F.softmax(logits_fp32 / max(tau, 1e-4), dim=-1)

        # hard one-hot via argmax; STE for gradients
        idx = torch.argmax(y_soft, dim=-1, keepdim=True)                   # [B*H, 1]
        y_hard = torch.zeros_like(y_soft).scatter_(dim=-1, index=idx, value=1.0)
        y_ste = (y_hard - y_soft).detach() + y_soft

        # reshape back to [B, H, G] preserving original dtype
        out_dtype = logits.dtype
        gear_probs_soft = y_soft.view(B, self.future_horizon, self.num_gears).to(out_dtype)
        gear_probs_hard = y_ste.view(B, self.future_horizon, self.num_gears).to(out_dtype)

        return raw_torque, gear_probs_soft, gear_probs_hard, brake_signal

    def forward(self, x: torch.Tensor, tau: float = 1.0):
        """
        Disable autocast internally for numerical stability (notably Gumbel).
        The outer training loop may wrap this call in its own autocast context.
        """
        with torch.amp.autocast('cuda', enabled=False):
            rt, gp_soft, gp_hard, br = self._forward_parallel(x.float(), tau=float(tau))
        # match input dtype (usually fp16 or fp32 from outer context)
        tgt_dtype = x.dtype
        return (
            rt.to(tgt_dtype),
            gp_soft.to(tgt_dtype),
            gp_hard.to(tgt_dtype),
            br.to(tgt_dtype),
        )
