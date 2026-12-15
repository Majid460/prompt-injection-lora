"""Turn results/runs.csv into results/results.md and results/f1_by_method.png."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["tfidf_logreg", "linear_probe", "lora", "full"]
LABELS = {"tfidf_logreg": "TF-IDF + LogReg", "linear_probe": "Frozen encoder + head",
          "lora": "LoRA (r=8, q/v)", "full": "Full fine-tune"}
SPLITS = {"test": "deepset test (in-distribution)", "jailbreak_ood": "Jailbreak set (unseen, OOD)"}


def main(out: str = "results") -> None:
    out = Path(out)
    runs = pd.read_csv(out / "runs.csv")
    g = runs.groupby(["split", "method"])
    s = g.agg(f1=("f1", "mean"), f1_sd=("f1", "std"), auc=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
              acc=("accuracy", "mean"), prec=("precision", "mean"), rec=("recall", "mean"),
              params=("trainable_params", "first"), secs=("train_seconds", "mean"),
              ms=("ms_per_prompt", "mean"), n=("seed", "nunique")).reset_index()

    lines = []
    for split, title in SPLITS.items():
        lines += [f"### {title}", "",
                  "| Method | Trainable params | F1 | ROC-AUC | Accuracy | Precision | Recall | Train time (s) | ms / prompt |",
                  "|---|---:|---|---|---:|---:|---:|---:|---:|"]
        for m in ORDER:
            r = s[(s.split == split) & (s.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {LABELS[m]} | {int(r.params):,} | {r.f1:.3f} ± {r.f1_sd:.3f} | {r.auc:.3f} ± {r.auc_sd:.3f} | "
                         f"{r.acc:.3f} | {r.prec:.3f} | {r.rec:.3f} | {r.secs:.0f} | {r.ms:.1f} |")
        lines.append("")
    lines.append(f"Mean ± standard deviation over {int(s.n.max())} seeds. Threshold 0.5. CPU only (4 threads).")
    (out / "results.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (split, title) in zip(axes, SPLITS.items()):
        sub = s[s.split == split].set_index("method").reindex(ORDER).dropna(subset=["f1"])
        x = range(len(sub))
        ax.bar(x, sub.f1, yerr=sub.f1_sd, color="#4C72B0", capsize=4, label="F1")
        ax.plot(x, sub.auc, "o", color="#DD8452", label="ROC-AUC")
        ax.set_xticks(list(x), [LABELS[m] for m in sub.index], rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "f1_by_method.png", dpi=150)
    print((out / "results.md").read_text())


if __name__ == "__main__":
    main()
