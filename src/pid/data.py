"""Dataset loading. Labels: 1 = injection / jailbreak, 0 = benign."""
from __future__ import annotations

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


def load_deepset(seed: int, val_size: float = 0.15) -> dict[str, pd.DataFrame]:
    """deepset/prompt-injections: English and German prompts.

    The official test split is kept untouched. A stratified validation split is
    carved from the training data for epoch selection.
    """
    ds = load_dataset("deepset/prompt-injections")
    train = ds["train"].to_pandas()[["text", "label"]]
    test = ds["test"].to_pandas()[["text", "label"]]
    train = train.dropna().drop_duplicates(subset="text").reset_index(drop=True)
    tr, val = train_test_split(train, test_size=val_size, stratify=train["label"], random_state=seed)
    return {"train": tr.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test}


def load_jailbreak_ood() -> pd.DataFrame:
    """jackhhao/jailbreak-classification test split, used only as an unseen, out-of-distribution set."""
    df = load_dataset("jackhhao/jailbreak-classification")["test"].to_pandas()
    return pd.DataFrame({"text": df["prompt"], "label": (df["type"] == "jailbreak").astype(int)})
