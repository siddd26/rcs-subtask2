# Italian Subtask B — Results and Evaluation

## Evaluation protocols

The current shared split groups records by normalized `yt_title`, keeping video
groups disjoint. The saved partition contains 1,710 training, 344 validation, and
346 reserved test examples. No final test evaluation is recorded.

Traditional-model hyperparameters were tuned with five-fold
`StratifiedGroupKFold` inside the training partition. The validation metrics below
are from the separate grouped validation partition; they are not the five-fold CV
means. The `Train CV Macro-F1` column reports the training-only CV score separately.

The historical XLM-RoBERTa comment-only result below used an older independent
359-sample held-out grouped fold from `StratifiedGroupKFold(5)`, not the
current shared 344-sample validation partition. It is shown separately and is
not ranked directly against the traditional models' held-out validation scores.
A fair comparison requires evaluating XLM-RoBERTa on the same saved 344
validation IDs while preserving the current train and test partitions.

## Current grouped validation results

### Traditional models and Improved TF-IDF

| Model | Validation accuracy | Validation Macro-F1 | Macro precision | Macro recall | Train CV Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.578488 | 0.516823 | 0.531170 | 0.514469 | 0.486397 |
| Linear SVM | 0.563953 | 0.489539 | 0.515820 | 0.489169 | 0.475349 |
| Multinomial Naive Bayes | 0.581395 | 0.468398 | 0.550669 | 0.480500 | 0.467141 |
| SGDClassifier | 0.575581 | 0.501018 | 0.528840 | 0.500006 | 0.474319 |
| Complement Naive Bayes | 0.590116 | 0.524039 | 0.544137 | 0.523467 | 0.498801 |
| Improved TF-IDF (comment + title block) | 0.627907 | 0.565306 | 0.576504 | 0.562871 | 0.532459 |

These are preserved values from
`grouped_tfidf_validation_20261210_124923_084372.json`. The improved model uses
separate comment and title TF-IDF blocks with the title block weighted 0.3.
**Improved TF-IDF is the best traditional grouped-validation result, with
Macro-F1 0.565306 (56.53%).**

### XLM-RoBERTa comment-only

| Validation protocol | Accuracy | Macro-F1 | Macro precision | Macro recall |
|---|---:|---:|---:|---:|
| Older independent 359-sample grouped fold | 0.651811 | 0.559040 (55.90%) | 0.563774 | 0.564419 |

This result uses `FacebookAI/xlm-roberta-base`, comment-only input, balanced class
weights, learning rate `1e-5`, five epochs, and maximum sequence length 256. The
recorded confusion matrix in the label order `no`, `yes_implicit`, `yes_explicit`
is:

```text
[[169, 18, 32],
 [ 28, 23, 17],
 [ 20, 10, 42]]
```

Source: `xlmr_comment_only_validation_metrics.json`. This is a historical result
from an older independent split and must not be ranked directly against the
344-sample current grouped-validation table. The test set was not evaluated.

## Historical preliminary random-split results

The following values are retained for audit history only. They came from a
random stratified 80/20 split and are not the current grouped evaluation.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 59.38% | 51.16% |
| Linear SVM | 58.96% | 52.33% |
| Multinomial Naive Bayes | 58.33% | 44.18% |
| SGDClassifier | 60.00% | 54.49% |
| Complement Naive Bayes | 56.25% | 51.21% |

Do not compare these preliminary values directly with grouped validation results.

## Other transformer runs and test status

Five later grouped LoRA variants predicted only `no` and had validation Macro-F1
`0.216993`; they are not selected results. A separate grouped run was interrupted
and is excluded from model selection. No final test metrics are available.
