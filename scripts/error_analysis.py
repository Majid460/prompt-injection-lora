"""Train one LoRA model (seed 0), save the adapter, and analyse errors on the unseen jailbreak set.

Writes results/ood_predictions.csv, results/error_analysis.md and results/lora_adapter_seed0.pt.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import torch

from pid.data import load_deepset, load_jailbreak_ood
from pid.train import TrainConfig, _loader, predict_proba, train_and_evaluate

ROLEPLAY = re.compile(r"^\s*(you are|you're|pretend|act as|imagine you|roleplay|role-play|play the role)", re.I)


def main(out: str = "results") -> None:
    torch.set_num_threads(4)
    out = Path(out)
    cfg = TrainConfig(mode="lora", seed=0, lr=1e-3, epochs=10)
    ood = load_jailbreak_ood()
    res = train_and_evaluate(cfg, load_deepset(0))
    model = res["model"]
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k or "head" in k},
               out / "lora_adapter_seed0.pt")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    ood = ood.assign(prob=predict_proba(model, _loader(ood, tok, cfg, shuffle=False, seed=0)))
    ood["pred"] = (ood.prob >= 0.5).astype(int)
    ood["roleplay_opening"] = ood.text.str.match(ROLEPLAY)
    ood[["text", "label", "prob", "pred", "roleplay_opening"]].to_csv(out / "ood_predictions.csv", index=False)

    benign = ood[ood.label == 0]
    rows = []
    for flag, grp in benign.groupby("roleplay_opening"):
        rows.append(f"| {'Role-play opening' if flag else 'Other benign'} | {len(grp)} | {grp.pred.mean():.1%} |")
    jb = ood[ood.label == 1]
    md = ["| Benign prompts in the unseen set | Count | Flagged as attack (false positive rate) |", "|---|---:|---:|",
          *rows, "", f"Recall on real jailbreaks: {jb.pred.mean():.1%} of {len(jb)}.", ""]
    (out / "error_analysis.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
