"""Plain PyTorch training loop with validation-based epoch selection."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .metrics import classification_metrics
from .model import PromptClassifier


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-multilingual-cased"
    mode: str = "lora"
    epochs: int = 6
    lr: float = 5e-4
    batch_size: int = 16
    max_length: int = 256
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lora_r: int = 8
    lora_alpha: int = 16
    seed: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(df: pd.DataFrame, tok, cfg: TrainConfig, shuffle: bool, seed: int) -> DataLoader:
    texts, labels = df["text"].tolist(), df["label"].tolist()

    def collate(batch):
        b_texts = [t for t, _ in batch]
        enc = tok(b_texts, truncation=True, max_length=cfg.max_length, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in batch], dtype=torch.long)
        return enc

    g = torch.Generator().manual_seed(seed)
    return DataLoader(list(zip(texts, labels)), batch_size=cfg.batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=g)


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        logits = model(batch["input_ids"], batch["attention_mask"])
        probs.append(torch.softmax(logits, dim=-1)[:, 1].numpy())
    return np.concatenate(probs)


def train_and_evaluate(cfg: TrainConfig, splits: dict[str, pd.DataFrame],
                       extra_eval: dict[str, pd.DataFrame] | None = None) -> dict:
    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = PromptClassifier(cfg.model_name, cfg.mode, lora_r=cfg.lora_r, lora_alpha=cfg.lora_alpha)
    trainable, total = model.parameter_counts()

    train_dl = _loader(splits["train"], tok, cfg, shuffle=True, seed=cfg.seed)
    val_dl = _loader(splits["val"], tok, cfg, shuffle=False, seed=cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_dl)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state, best_epoch, history = -1.0, None, -1, []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_dl:
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits, batch["labels"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item() * len(batch["labels"])
        val = classification_metrics(splits["val"]["label"], predict_proba(model, val_dl))
        history.append({"epoch": epoch, "train_loss": running / len(splits["train"]), **{f"val_{k}": v for k, v in val.items()}})
        if val["f1"] > best_f1:
            best_f1, best_epoch = val["f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()
                          if any(s in k for s in ("lora_", "head")) or cfg.mode == "full"}
    train_seconds = time.time() - t0

    model.load_state_dict(best_state, strict=False)
    results = {"mode": cfg.mode, "seed": cfg.seed, "best_epoch": best_epoch, "trainable_params": trainable,
               "total_params": total, "train_seconds": round(train_seconds, 1), "history": history}
    evals = {"test": splits["test"], **(extra_eval or {})}
    for name, df in evals.items():
        dl = _loader(df, tok, cfg, shuffle=False, seed=cfg.seed)
        t1 = time.time()
        m = classification_metrics(df["label"], predict_proba(model, dl))
        m["ms_per_prompt"] = 1000 * (time.time() - t1) / len(df)
        results[name] = m
    results["model"] = model
    return results
