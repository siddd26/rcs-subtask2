# StereoQueerEval – Experiment Log

## Project information

- Project: StereoQueerEval
- Task: SemEval 2027 Task 8 – Subtask B, 3-class hate-speech classification
- Dataset language: Italian
- Dataset size: 2400 examples
- Current evaluation: normalized `yt_title` grouped train/validation/test partitions
- Model selection: validation Macro-F1; final test partition remains untouched
- Traditional-model tuning: five-fold `StratifiedGroupKFold` on training data only

## Historical preliminary random-split results

- Logistic Regression: Accuracy 0.593750; Macro-F1 0.5116
- Linear SVM: Accuracy 0.589583; Macro-F1 0.5233
- Multinomial Naive Bayes: Accuracy 0.583333; Macro-F1 0.4418
- SGDClassifier: Accuracy 0.600000; Macro-F1 0.5449
- Complement Naive Bayes: Accuracy 0.562500; Macro-F1 0.5121

These are preliminary random-split results, retained for audit history. They are
not directly comparable with the current grouped-validation results.

## Current grouped-validation results

Traditional model validation scores follow five-fold grouped CV tuning on the
training partition and are measured separately on the held-out grouped validation
partition. Full per-model metrics are in
`results/subtask_b_model_comparison.md`.

The best recorded traditional grouped-validation result is Improved TF-IDF
(comment + title block):

- Validation Macro-F1: **0.565306 (56.53%)**
- Validation Accuracy: **0.627907**
- Macro Precision: **0.576504**
- Macro Recall: **0.562871**
- Train-only five-fold grouped CV Macro-F1: **0.532459**

### XLM-RoBERTa comment-only experiment

- Model: `FacebookAI/xlm-roberta-base`
- Input: `yt_comment` only
- Historical validation: older independent held-out fold from `StratifiedGroupKFold(5)`,
  grouped by `yt_title`
- Split status: 359 validation samples; not the current saved 344-sample
  `data/splits/validation_ids.txt` partition
- Random seed: 42
- Epochs: 5
- Learning rate: 1e-5
- Maximum sequence length: 256
- Class weighting: balanced

### Results

| Metric | Score |
|---|---:|
| Historical 359-sample grouped-fold Macro-F1 | **0.559040 (55.90%)** |
| Single-fold validation Accuracy | 0.651811 |
| Single-fold Macro Precision | 0.563774 |
| Single-fold Macro Recall | 0.564419 |

This is an older independent grouped fold, not a five-fold average, not the
current shared 344-sample validation partition, and not a final test score.
It should not be ranked directly against the current traditional-model results.
A fair comparison requires evaluating XLM-RoBERTa on the same saved 344
validation IDs while keeping the train and test partitions fixed. The test set
was not evaluated.

### Result artifacts
- `results/xlmr_comment_only_training_history.csv`
- `results/xlmr_comment_only_validation_metrics.json`
- `results/grouped_tfidf_validation_20261210_124923_084372.json`