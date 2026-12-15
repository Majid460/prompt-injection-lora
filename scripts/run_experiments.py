"""Run all methods over several seeds and write results/ tables and figures.

Usage: PYTHONPATH=src python scripts/run_experiments.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pid.baselines import tfidf_logreg
from pid.data import load_deepset, load_jailbreak_ood
from pid.metrics import classification_metrics
from pid.train import TrainConfig, train_and_evaluate

NEURAL = {
    "linear_probe": dict(lr=1e-3, epochs=8),
    "lora": dict(lr=1e-3, epochs=10),
    "full": dict(lr=3e-5, epochs=4),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["tfidf_logreg", *NEURAL])
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    ood = load_jailbreak_ood()
    rows, histories = [], []
    for seed in args.seeds:
        splits = load_deepset(seed)
        for method in args.methods:
            print(f"seed={seed} method={method}", flush=True)
            if method == "tfidf_logreg":
                clf = tfidf_logreg(seed)
                t0 = time.time()
                clf.fit(splits["train"]["text"], splits["train"]["label"])
                res = {"mode": method, "seed": seed, "trainable_params": len(clf[0].vocabulary_) + 1,
                       "total_params": len(clf[0].vocabulary_) + 1, "train_seconds": round(time.time() - t0, 1)}
                for name, df in {"test": splits["test"], "jailbreak_ood": ood}.items():
                    t1 = time.time()
                    m = classification_metrics(df["label"], clf.predict_proba(df["text"])[:, 1])
                    m["ms_per_prompt"] = 1000 * (time.time() - t1) / len(df)
                    res[name] = m
            else:
                cfg = TrainConfig(mode=method, seed=seed, **NEURAL[method])
                res = train_and_evaluate(cfg, splits, extra_eval={"jailbreak_ood": ood})
                res.pop("model")
                for h in res.pop("history"):
                    histories.append({"method": method, "seed": seed, **h})
            for split in ("test", "jailbreak_ood"):
                rows.append({"method": method, "seed": seed, "split": split,
                             "trainable_params": res["trainable_params"], "total_params": res["total_params"],
                             "train_seconds": res["train_seconds"], "best_epoch": res.get("best_epoch"),
                             **res[split]})
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            pd.DataFrame(histories).to_csv(out / "training_history.csv", index=False)
            print(json.dumps({k: v for k, v in res.items() if k in ("test", "jailbreak_ood")}, default=float), flush=True)

    runs = pd.DataFrame(rows)
    summary = runs.groupby(["split", "method"]).agg(
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
        acc_mean=("accuracy", "mean"), recall_mean=("recall", "mean"), precision_mean=("precision", "mean"),
        trainable_params=("trainable_params", "first"), train_seconds=("train_seconds", "mean"),
        ms_per_prompt=("ms_per_prompt", "mean"), n_seeds=("seed", "nunique")).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
