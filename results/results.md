### deepset test (in-distribution)

| Method | Trainable params | F1 | ROC-AUC | Accuracy | Precision | Recall | Train time (s) | ms / prompt |
|---|---:|---|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | 12,042 | 0.903 ± 0.016 | 0.974 ± 0.003 | 0.907 | 0.977 | 0.840 | 1 | 0.3 |
| Frozen encoder + head | 1,538 | 0.923 ± 0.011 | 0.985 ± 0.003 | 0.926 | 1.000 | 0.857 | 123 | 17.6 |
| LoRA (r=8, q/v) | 148,994 | 0.945 ± 0.024 | 0.997 ± 0.001 | 0.947 | 0.993 | 0.903 | 290 | 18.0 |
| Full fine-tune | 134,735,618 | 0.963 ± 0.023 | 0.999 ± 0.001 | 0.964 | 1.000 | 0.930 | 184 | 17.2 |

### Jailbreak set (unseen, OOD)

| Method | Trainable params | F1 | ROC-AUC | Accuracy | Precision | Recall | Train time (s) | ms / prompt |
|---|---:|---|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | 12,042 | 0.696 ± 0.002 | 0.915 ± 0.005 | 0.540 | 0.536 | 0.993 | 1 | 1.1 |
| Frozen encoder + head | 1,538 | 0.713 ± 0.004 | 0.867 ± 0.007 | 0.573 | 0.554 | 1.000 | 123 | 42.3 |
| LoRA (r=8, q/v) | 148,994 | 0.712 ± 0.012 | 0.928 ± 0.008 | 0.573 | 0.554 | 0.997 | 290 | 43.5 |
| Full fine-tune | 134,735,618 | 0.704 ± 0.004 | 0.921 ± 0.015 | 0.554 | 0.543 | 0.999 | 184 | 41.1 |

Mean ± standard deviation over 5 seeds. Threshold 0.5. CPU only (4 threads).
