"""Transformer encoder + mean pooling + linear head, with three adaptation modes."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from .lora import count_parameters, inject_lora

MODES = ("linear_probe", "lora", "full")


class PromptClassifier(nn.Module):
    def __init__(self, model_name: str, mode: str, lora_r: int = 8, lora_alpha: int = 16,
                 lora_targets: tuple[str, ...] = ("q_lin", "v_lin"), head_dropout: float = 0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(hidden, 2))

        if mode in ("linear_probe", "lora"):
            for p in self.encoder.parameters():
                p.requires_grad = False
        if mode == "lora":
            n = inject_lora(self.encoder, lora_targets, r=lora_r, alpha=lora_alpha)
            if n == 0:
                raise RuntimeError(f"no layers named {lora_targets} found for LoRA")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.head(pooled)

    def parameter_counts(self) -> tuple[int, int]:
        return count_parameters(self)
