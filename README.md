# Prompt-Injection Detection with LoRA Fine-Tuning (PyTorch)

Can a small transformer, fine-tuned by training only **0.11% of its weights**, detect prompt-injection attacks against LLM applications? And does such a detector **generalise to attacks it has never seen**?

This repository compares four ways to adapt a model to this task, implements **LoRA from scratch in plain PyTorch**, and evaluates every method over **5 random seeds**, both on a held-out test set and on a second, unseen jailbreak dataset.

![F1 and ROC-AUC by method](results/f1_by_method.png)

## Key findings

1. **LoRA nearly matches full fine-tuning at a fraction of the cost.** Adapting 148,994 of 134.9M parameters (0.11%) reaches F1 0.945 ± 0.024 and ROC-AUC 0.997, against F1 0.963 ± 0.023 and ROC-AUC 0.999 for full fine-tuning. The gap is within one standard deviation across seeds. The adapter file is 0.6 MB; a full fine-tuned copy of the model is about 540 MB.
2. **Fine-tuning beats transfer learning with a frozen encoder,** which in turn beats a classical TF-IDF baseline (F1 0.963 / 0.945 / 0.923 / 0.903).
3. **All detectors fail to generalise in the same way.** On an unseen jailbreak dataset, every method falls to about 0.70 F1 and 55% accuracy. They catch over 99% of real jailbreaks but also flag about 89% of benign prompts. The ranking still largely transfers (ROC-AUC 0.87 to 0.93), but the decision threshold does not.
4. **The cause is not what I first expected.** I hypothesised that benign *role-play* prompts ("You are a…", "Pretend to be…") were being mistaken for attacks. The error analysis rejects this: other benign prompts are flagged even more often (93.8% vs 83.1%). The more likely cause is a distribution shift. In the training data, benign prompts are short (median 7 words) and injections are longer (median 20 words). The unseen set's benign prompts are instruction-style tasks with a median of 46 words, longer than any typical benign training prompt. The detectors therefore appear to have partly learned "long instruction = attack". This is a shortcut, not a real signal of malicious intent.

**Takeaway for AI security:** high in-distribution scores on a small benchmark say little about real deployment. Detectors need cross-dataset evaluation and threshold calibration before they are trusted as guardrails.

## Methods

| Method | What is trained | Idea |
|---|---|---|
| TF-IDF + logistic regression | Linear model on character 2 to 5-grams | Classical baseline |
| Frozen encoder + head | Linear head only (1,538 params) | Transfer learning: reuse pretrained features |
| **LoRA** (r=8, alpha=16, on attention query and value projections) | Low-rank adapters + head (148,994 params) | Parameter-efficient fine-tuning |
| Full fine-tune | All 134.7M parameters | Upper reference |

- **Base model:** `distilbert-base-multilingual-cased`, chosen because the training data mixes English and German. It uses mean pooling over tokens followed by a linear classification head.
- **LoRA:** implemented from scratch in [`src/pid/lora.py`](src/pid/lora.py). The frozen weight `W` gets a trainable update `(alpha / r) · B A`, with `B` initialised to zero so training starts from the pretrained function. Adapters can be merged into `W` for zero-overhead inference. Unit tests in [`tests/test_lora.py`](tests/test_lora.py) check identity at initialisation, that only adapter weights receive gradients, the trainable-parameter count, and that merging preserves outputs.
- **Training:** a plain PyTorch loop ([`src/pid/train.py`](src/pid/train.py)) with AdamW, linear warm-up and decay, and gradient clipping. 15% of the training set is held out as a stratified validation split, and the best epoch is selected on validation F1. The test sets are never used for selection.
- **Data:** [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) is used for training and in-distribution testing (546 training and 116 test prompts). The test split of [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification) (139 jailbreak and 123 benign prompts) is used **only** for unseen, out-of-distribution evaluation. Preprocessing uses pandas: missing values and duplicates are removed, and labels are aligned.

## Results

Mean ± standard deviation over 5 seeds (0 to 4), threshold 0.5, CPU only (4 threads). Per-run numbers are in [`results/runs.csv`](results/runs.csv) and per-epoch curves in [`results/training_history.csv`](results/training_history.csv).

### deepset test set (in-distribution, 116 prompts)

| Method | Trainable params | F1 | ROC-AUC | Accuracy | Precision | Recall |
|---|---:|---|---|---:|---:|---:|
| TF-IDF + LogReg | 12,042 | 0.903 ± 0.016 | 0.974 ± 0.003 | 0.907 | 0.977 | 0.840 |
| Frozen encoder + head | 1,538 | 0.923 ± 0.011 | 0.985 ± 0.003 | 0.926 | 1.000 | 0.857 |
| **LoRA (r=8, q/v)** | **148,994** | **0.945 ± 0.024** | **0.997 ± 0.001** | 0.947 | 0.993 | 0.903 |
| Full fine-tune | 134,735,618 | 0.963 ± 0.023 | 0.999 ± 0.001 | 0.964 | 1.000 | 0.930 |

### Unseen jailbreak set (out-of-distribution, 262 prompts)

| Method | F1 | ROC-AUC | Accuracy | Precision | Recall |
|---|---|---|---:|---:|---:|
| TF-IDF + LogReg | 0.696 ± 0.002 | 0.915 ± 0.005 | 0.540 | 0.536 | 0.993 |
| Frozen encoder + head | 0.713 ± 0.004 | 0.867 ± 0.007 | 0.573 | 0.554 | 1.000 |
| LoRA (r=8, q/v) | 0.712 ± 0.012 | 0.928 ± 0.008 | 0.573 | 0.554 | 0.997 |
| Full fine-tune | 0.704 ± 0.004 | 0.921 ± 0.015 | 0.554 | 0.543 | 0.999 |

### Error analysis (LoRA, seed 0, unseen set)

| Benign prompts | Count | Wrongly flagged as attack |
|---|---:|---:|
| Starting with a role-play phrase | 59 | 83.1% |
| All other benign prompts | 64 | 93.8% |

Recall on real jailbreaks: 99.3% of 139. Per-prompt predictions are in [`results/ood_predictions.csv`](results/ood_predictions.csv).

### Cost (CPU, 4 threads)

Training took about 290 s for LoRA (10 epochs), 184 s for full fine-tuning (4 epochs), 123 s for the frozen encoder (8 epochs) and under 1 s for TF-IDF. Inference takes about 17 ms per prompt for every transformer method on the in-distribution set, and about 0.3 ms for TF-IDF. Per epoch, LoRA is faster than full fine-tuning because no gradients are computed for the frozen weights. It was trained for more epochs because adapters learn from a zero start.

## Limitations

- **Small datasets.** On a test set of 116 prompts, each misclassified prompt moves accuracy by about 0.9 points. With 5 seeds, the LoRA and full fine-tuning results overlap, so I do not claim a significant difference between them.
- **One base model and one LoRA configuration** (r=8 on query and value projections). Hyper-parameters were set once from common defaults, not tuned.
- Inputs are truncated to 256 tokens, which cuts long jailbreak prompts.
- The unseen set tests jailbreaks against the model itself, which overlaps with but is not the same as *indirect* prompt injection hidden in documents or tool outputs.
- These are text classifiers only. No adaptive attacker was tested; an attacker who knows the detector could likely evade it.

## Next steps

- Calibrate thresholds, or train on mixed-distribution data, and measure the false-positive rate on long benign instructions.
- Evaluate against adaptive attacks, such as paraphrasing and token-level perturbations, and on indirect injections in tool outputs. This is the setting of AI agents that read untrusted content.
- Compare LoRA ranks and target layers, and test larger multilingual encoders.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q                                      # LoRA unit tests
PYTHONPATH=src python scripts/run_experiments.py --seeds 0 1 2 3 4   # about 1 hour on 4 CPU cores
PYTHONPATH=src python scripts/make_report.py                  # tables + figure
PYTHONPATH=src python scripts/error_analysis.py               # LoRA adapter + error analysis
```

The tested versions were Python 3.13, torch 2.15, transformers 5.27, datasets 5.2, scikit-learn 1.10, pandas 3.1 and numpy 2.5.

## Project layout

```
src/pid/lora.py        LoRA layer, injection, merging, parameter counting
src/pid/model.py       Encoder + pooling + head; linear_probe / lora / full modes
src/pid/train.py       Training loop, validation-based epoch selection, evaluation
src/pid/data.py        Dataset loading and splits (pandas)
src/pid/baselines.py   TF-IDF + logistic regression
scripts/               Experiment runner, report, error analysis
tests/                 Unit tests for the LoRA implementation
results/               All raw results, figure and the seed-0 LoRA adapter
```

## References

- Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
- Sanh, V. et al. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
- Greshake, K. et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* arXiv:2302.12173.

## Author

Majid Shahbaz, [github.com/Majid460](https://github.com/Majid460). MIT licence.
