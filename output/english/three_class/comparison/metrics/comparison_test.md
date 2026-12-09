| Model | Type | Accuracy | Precision (macro) | Recall (macro) | Macro F1 (3-class, official) | Binary-collapsed macro F1 |
|---|---|---:|---:|---:|---:|---:|
| Baseline (3-class): Logistic Regression (word TF-IDF) | baseline, three-class | 0.5786 | 0.5449 | 0.5424 | 0.5433 | 0.6920 |
| Baseline (3-class): Linear SVM (word TF-IDF) | baseline, three-class | 0.5786 | 0.5352 | 0.5166 | 0.5153 | 0.6719 |
| Baseline (3-class): Logistic Regression (word + char TF-IDF) | baseline, three-class | 0.6087 | 0.5853 | 0.5863 | 0.5854 | 0.7241 |
| Baseline (3-class): Complement Naive Bayes (word TF-IDF) | baseline, three-class | 0.5803 | 0.5405 | 0.5321 | 0.5309 | 0.6906 |
| Baseline (3-class): Linear SVM (word + char TF-IDF) | baseline, three-class | 0.6304 | 0.5933 | 0.5797 | 0.5824 | 0.7423 |
| Baseline (3-class): Majority class (always `no`) | baseline, three-class | 0.4716 | 0.1572 | 0.3333 | 0.2136 | 0.3205 |
| Twitter RoBERTa (twitter-roberta-base-hate-latest), seed 42 | transformer, fine-tuned (3-class) | 0.6120 | 0.6181 | 0.5966 | 0.5979 | 0.7537 |
| Twitter RoBERTa (twitter-roberta-base-hate-latest), mean ± sd over 3 seeds | transformer, fine-tuned (3-class) | 0.6332 ± 0.0184 | 0.6177 ± 0.0031 | 0.6063 ± 0.0084 | 0.6083 ± 0.0091 | 0.7603 ± 0.0068 |
| DeBERTa-v3-base, seed 42 | transformer, fine-tuned (3-class) | 0.6555 | 0.6204 | 0.6148 | 0.6167 | 0.7675 |
| DeBERTa-v3-base, mean ± sd over 3 seeds | transformer, fine-tuned (3-class) | 0.6421 ± 0.0134 | 0.6045 ± 0.0171 | 0.5995 ± 0.0184 | 0.5985 ± 0.0226 | 0.7551 ± 0.0212 |
| HateBERT, seed 42 | transformer, fine-tuned (3-class) | 0.6003 | 0.5776 | 0.5762 | 0.5766 | 0.7095 |
| HateBERT, mean ± sd over 3 seeds | transformer, fine-tuned (3-class) | 0.6070 ± 0.0067 | 0.5781 ± 0.0058 | 0.5797 ± 0.0039 | 0.5784 ± 0.0049 | 0.7153 ± 0.0050 |
| mDeBERTa-v3-base, seed 42 | transformer, fine-tuned (3-class) | 0.6003 | 0.5657 | 0.5586 | 0.5611 | 0.7190 |
| mDeBERTa-v3-base, mean ± sd over 3 seeds | transformer, fine-tuned (3-class) | 0.6037 ± 0.0170 | 0.5769 ± 0.0392 | 0.5672 ± 0.0406 | 0.5671 ± 0.0377 | 0.7243 ± 0.0206 |
