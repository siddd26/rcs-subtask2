| Model | Type | Accuracy | Precision (macro) | Recall (macro) | Macro F1 |
|---|---|---:|---:|---:|---:|
| Baseline: Logistic Regression (word TF-IDF) | baseline (reproduced) | 0.7074 | 0.7064 | 0.7065 | 0.7065 |
| Baseline: Linear SVM (word TF-IDF) | baseline (reproduced) | 0.6973 | 0.6964 | 0.6964 | 0.6964 |
| Baseline: Logistic Regression (word + char TF-IDF) | baseline (reproduced) | 0.7324 | 0.7319 | 0.7325 | 0.7320 |
| Baseline: Complement Naive Bayes (word TF-IDF) | baseline (reproduced) | 0.7107 | 0.7116 | 0.7121 | 0.7106 |
| Baseline: Linear SVM (word + char TF-IDF) | baseline (reproduced) | 0.7324 | 0.7317 | 0.7321 | 0.7319 |
| Twitter RoBERTa, pretrained head (no fine-tuning) | transformer, zero-shot | 0.5368 | 0.7013 | 0.5608 | 0.4539 |
| Twitter RoBERTa (twitter-roberta-base-hate-latest), seed 42 | transformer, fine-tuned | 0.7709 | 0.7720 | 0.7680 | 0.7688 |
| Twitter RoBERTa (twitter-roberta-base-hate-latest), mean ± sd over 3 seeds | transformer, fine-tuned | 0.7637 ± 0.0186 | 0.7653 ± 0.0165 | 0.7605 ± 0.0202 | 0.7611 ± 0.0202 |
| DeBERTa-v3-base, seed 42 | transformer, fine-tuned | 0.7391 | 0.7397 | 0.7360 | 0.7367 |
| DeBERTa-v3-base, mean ± sd over 3 seeds | transformer, fine-tuned | 0.7620 ± 0.0218 | 0.7628 ± 0.0224 | 0.7619 ± 0.0245 | 0.7611 ± 0.0231 |
| HateBERT, seed 42 | transformer, fine-tuned | 0.7358 | 0.7363 | 0.7326 | 0.7333 |
| HateBERT, mean ± sd over 3 seeds | transformer, fine-tuned | 0.7430 ± 0.0063 | 0.7429 ± 0.0057 | 0.7408 ± 0.0071 | 0.7413 ± 0.0069 |
| mDeBERTa-v3-base, seed 42 | transformer, fine-tuned | 0.7174 | 0.7165 | 0.7158 | 0.7161 |
| mDeBERTa-v3-base, mean ± sd over 3 seeds | transformer, fine-tuned | 0.7168 ± 0.0010 | 0.7193 ± 0.0062 | 0.7179 ± 0.0038 | 0.7160 ± 0.0008 |
