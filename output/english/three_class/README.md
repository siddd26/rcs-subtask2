# English Hugging Face experiments — three-class (official Subtask B labels)

Results of Manthan's English transformer experiments on the **three official labels** of StereoQueerEval Subtask B:
`no` = 0, `yes_explicit` = 1, `yes_implicit` = 2 (the organisers' scorer order and the Dutch BERTje order).
Main metric: the official three-class macro-F1, `f1_score(..., labels=[0, 1, 2], average="macro", zero_division=0)`.
Every run also reports a binary-collapsed macro-F1 (`no` vs `yes_*`) for comparison with the earlier binary experiments (the binary result files were removed from the repository on 2026-12-09; they remain in Git history before that date).

The binary experiments' result files were removed from the repository on 2026-12-09 (they remain in Git history); the binary notebooks and the binary DeBERTa model are kept.

## Setup

- **Data and split:** `data/english/english_subtask2.tsv`, the same 1,793 / 598 / 598 split as the binary runs and the English baselines (stratified on the binary label, `random_state=42`). Test: 282 `no`, 166 `yes_explicit`, 150 `yes_implicit`.
- **Training:** the same settings as the binary runs: learning rate 2e-5, batch size 16, weight decay 0.01, max length 256, up to 5 epochs with early stopping on validation macro-F1 (patience 2), warm-up 0.1, fp16. Seeds 42, 43 and 44. Only the labels differ.
- **Twitter RoBERTa** starts from the hate-tuned weights, but its binary output layer is replaced by a new three-class one.
- **Runs:** Kaggle, Tesla T4, 9 December 2026. All 12 runs completed in fp16 with finite losses. The seed-42 model of every type was loaded through `model_manager.HateSpeechModelManager` and gave the same label on 50 of 50 test comments.
- **Selection:** on validation only. Test was predicted once per run, after training.

## Results on the 598 test comments

| Model | Validation, seed 42 | Test, seed 42 | Test, mean ± sd (3 seeds) | Binary-collapsed test, seed 42 |
|---|---:|---:|---:|---:|
| **Twitter RoBERTa (selected by validation)** | **0.5781** | 0.5979 | **0.6083 ± 0.0091** | 0.7537 |
| DeBERTa-v3-base | 0.5708 | **0.6167** | 0.5985 ± 0.0226 | **0.7675** |
| HateBERT | 0.5650 | 0.5766 | 0.5784 ± 0.0049 | 0.7095 |
| mDeBERTa-v3-base | 0.5228 | 0.5611 | 0.5671 ± 0.0377 | 0.7190 |

**Three-class baselines.** The group's English baselines are binary. As a three-class reference, the comparison notebook applies the same five TF-IDF pipelines, text cleaning and selection rule (`data/english/verify_baseline_split.py`: hyperparameter chosen on validation, refit on train + validation) to the three labels:

| Baseline (three labels) | Validation | Test |
|---|---:|---:|
| **Logistic Regression, word TF-IDF (chosen by validation)** | **0.5224** | 0.5433 |
| Logistic Regression, word + char TF-IDF | 0.5113 | 0.5854 |
| Linear SVM, word + char TF-IDF | 0.5065 | 0.5824 |
| Complement Naive Bayes, word TF-IDF | 0.4901 | 0.5309 |
| Linear SVM, word TF-IDF | 0.4921 | 0.5153 |
| Majority class (always `no`) | – | 0.2136 |

For scale: the Dutch BERTje three-class test score is 0.5331. It is a different language and test set, so it is not a direct comparison.

## Significance against the three-class baseline chosen by validation

Seed 42 of each model against Logistic Regression (word TF-IDF): paired bootstrap 95% interval for the macro-F1 difference (2,000 resamples) and exact McNemar test on correct and wrong predictions.

| Model | Macro-F1 difference | 95% interval | McNemar p |
|---|---:|---|---:|
| Twitter RoBERTa | +0.055 | +0.008 to +0.102 | 0.177 |
| DeBERTa-v3-base | +0.073 | +0.024 to +0.119 | 0.0009 |
| HateBERT | +0.033 | −0.014 to +0.081 | 0.378 |
| mDeBERTa-v3-base | +0.018 | −0.028 to +0.064 | 0.378 |

- **DeBERTa-v3** is clearly better than the baseline on both tests, and stays so after a Bonferroni correction for four comparisons (0.0009 < 0.0125).
- **Twitter RoBERTa**, the model selected by validation, has a macro-F1 interval above zero, but its McNemar test is not significant, so the evidence is weaker.
- **HateBERT and mDeBERTa** are not significantly better than the baseline.
- **Caveat:** the word + char TF-IDF baseline scores 0.5854 on test but was not chosen by validation. Against it the gaps are much smaller (next section).

## Saved three-class baseline model

`models/english/model_ENG_3class.joblib` is the English model the API uses (in `MODEL_REGISTRY` since 2026-12-09). It is the three-class counterpart of the group's earlier binary API model `models/english/model_ENG.joblib`, with the same pipeline (Logistic Regression on word + character TF-IDF), cleaning, split and procedure (C chosen on validation, refit on train + validation). Only the labels differ. It was chosen as the counterpart of the existing model, not by its test score. Script: `data/english/train_baseline_three_class.py`; details in `models/english/model_ENG_3class.json`.

| | Validation | Test macro-F1 | Test accuracy | Binary-collapsed |
|---|---:|---:|---:|---:|
| `model_ENG_3class.joblib` (C = 0.1) | 0.5113 | **0.5854** | 0.6087 | 0.7241 |

Recall by label: `no` 0.688, `yes_explicit` 0.584, `yes_implicit` 0.487. Loaded through `model_manager.HateSpeechModelManager` (type `sklearn_pipeline`, preprocessor `english`, labels `no` / `yes_explicit` / `yes_implicit`, `hate_class_ids` [1, 2]), it gives the same label on all 598 test comments.

With three labels, `model_manager`'s `hate_score` is P(`yes_explicit`) + P(`yes_implicit`), while `prediction` is the single most likely label, so `hate_score` can be above 0.5 when the prediction is `no` (for example 0.38 `no`, 0.33 and 0.29 for the two hate labels). Use `prediction` for the label.

**Transformers (seed 42) against this model:**

| Model | Macro-F1 difference | 95% interval | McNemar p |
|---|---:|---|---:|
| Twitter RoBERTa | +0.013 | −0.034 to +0.059 | 0.94 |
| DeBERTa-v3-base | +0.031 | −0.015 to +0.078 | 0.049 |
| HateBERT | −0.009 | −0.055 to +0.036 | 0.77 |
| mDeBERTa-v3-base | −0.024 | −0.069 to +0.020 | 0.77 |

Against this stronger baseline, **no transformer is clearly better**: DeBERTa-v3's McNemar p is just under 0.05, but its bootstrap interval includes zero and it does not survive a correction for four comparisons. File: `baseline/significance_transformers_vs_model_ENG_3class.csv`.

## Which model is best?

- **By validation, the pre-set selection rule:** Twitter RoBERTa, seed 42, at 0.5781. DeBERTa-v3 is close behind at 0.5708.
- **Averaged over seeds:** Twitter RoBERTa has the best and most stable test score, 0.6083 ± 0.0091.
- **Highest single test score:** DeBERTa-v3 seed 42 at 0.6167. Its seeds vary more (0.573–0.617).
- **Summary:** Twitter RoBERTa and DeBERTa-v3 are about equally good on three classes. They are 0.06–0.07 above the three-class baseline chosen by validation (0.5433), but only 0.01–0.03, not clearly significant, above the word + char TF-IDF baseline (0.5854, `model_ENG_3class.joblib`).

The weights of these experiment runs (trained on the train split only) were not kept. For the official test set, all four models were retrained on all 2,989 labelled comments; those weights are in the GitHub Release [`english-3class-full-v1`](https://github.com/siddd26/rcs-subtask2/releases/tag/english-3class-full-v1) (see `final_full_data/`). The English API uses `models/english/model_ENG_3class.joblib`.

## Three-class models scored as no vs hate

Collapsing the three-class predictions to `no` vs hate gives:

| Model | Three-class model, collapsed | Binary-trained model | Best binary baseline |
|---|---:|---:|---:|
| Twitter RoBERTa | 0.7537 | 0.7688 | 0.7320 |
| DeBERTa-v3-base | 0.7675 | 0.7367 | 0.7320 |
| HateBERT | 0.7095 | 0.7333 | 0.7320 |
| mDeBERTa-v3-base | 0.7190 | 0.7161 | 0.7320 |

Learning the finer labels costs little for plain hate detection. For DeBERTa-v3 seed 42 the collapsed score is even higher than the binary-trained model's. With one seed each, these differences are within run-to-run variation.

## Error analysis (seed 42, test)

Recall of each label:

| Label | n | Baseline | Twitter RoBERTa | DeBERTa-v3 | HateBERT | mDeBERTa |
|---|---:|---:|---:|---:|---:|---:|
| `no` | 282 | 0.702 | 0.670 | **0.794** | 0.684 | 0.748 |
| `yes_explicit` | 166 | 0.578 | 0.566 | **0.657** | 0.584 | 0.554 |
| `yes_implicit` | 150 | 0.347 | **0.553** | 0.393 | 0.460 | 0.373 |

Error types (counts out of 598):

| | Baseline | Twitter RoBERTa | DeBERTa-v3 | HateBERT | mDeBERTa |
|---|---:|---:|---:|---:|---:|
| correct | 346 | 366 | **392** | 359 | 359 |
| hate predicted as `no` | 100 | **52** | 81 | 84 | 97 |
| `no` predicted as hate | 84 | 93 | **58** | 89 | 71 |
| explicit ↔ implicit confused | 68 | 87 | 67 | 66 | 71 |

- **Implicit hate is the hardest label.** It is the lowest recall for every model; the baseline finds only 35% of implicit comments.
- **Twitter RoBERTa** finds the most implicit hate (55%) and misses the fewest hate comments, but marks more harmless comments as hate.
- **DeBERTa-v3** is the most precise: it has the fewest false alarms and the best `no` and `yes_explicit` recall, but finds only 39% of implicit hate.
- **Confusing explicit with implicit hate** accounts for 66–87 errors per model, a large share of all errors.

`comparison/error_analysis/manual_review_misclassified.tsv` lists the 501 test comments that at least one transformer got wrong, with every model's prediction and empty columns for manual coding.

## Files

| Where | What |
|---|---|
| `comparison/metrics/comparison_test.md` / `.csv` | comparison table (all metrics) |
| `comparison/metrics/baselines_three_class.csv` | the five TF-IDF pipelines and the majority class on three labels |
| `comparison/metrics/transformers_all_seeds.csv` | validation and test scores of all 12 runs |
| `comparison/metrics/significance_vs_best_baseline.csv` | bootstrap intervals and McNemar tests |
| `comparison/metrics/binary_view.csv` | three-class models collapsed to binary vs the binary runs |
| `comparison/predictions/baseline3_*_test_predictions.tsv` | three-class baseline test predictions |
| `final_full_data/` | the four models retrained on all 2,989 labelled comments for the official test set (training summary; weights in GitHub Release `english-3class-full-v1`) |
| `baseline/` | the saved three-class baseline model's metrics, classification report, test predictions and significance tests |
| `comparison/error_analysis/` | recall by label, error types, errors by stereotype, error overlap, comments for manual review |
| `<model>/` | per model and seed: metrics, classification reports, confusion matrices, epoch logs, training curves, validation/test predictions (with per-label probabilities), misclassified comments, configs and environment |

`<model>` is one of `twitter_roberta`, `deberta_v3`, `hatebert`, `mdeberta_v3`.

The notebooks are `notebooks/english_hf_3class_01…05_*.ipynb`. They are generated by `notebooks/english_hf_3class_build_notebooks.py`, which reuses the binary builder's code and changes only what the three labels need.

- **Reproduce:** run notebooks 01–04 on a T4 GPU (Kaggle or Colab), then notebook 05 on CPU.
- **Recorded paths:** paths inside recorded configs (e.g. `saved_model_dir`) are the original Kaggle paths.
