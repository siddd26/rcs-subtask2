# English Transformer Experiments – StereoQueerEval Subtask B (binary setup)

Branch: `Manthan`. This work adds two fine-tuned transformer models for English and compares them with the existing English baselines in `notebooks/ENG/`. No existing baseline file, model or result is changed.

**Status:** Stage 1 (inspection) complete. Later sections are filled in as each stage is completed. Sections marked *planned* have not been run.

## 1. Objective

Measure whether two pretrained transformers improve on the existing English TF-IDF baselines when evaluated on **the same test records, the same label mapping, and the same metric**:

1. `cardiffnlp/twitter-roberta-base-hate-latest`
2. `microsoft/deberta-v3-base`

## 2. Task definition and the label decision

Official task (SemEval 2027 Task 8, StereoQueerEval, Subtask B – "Hate Speech Classification"; called "Subtask 2" in this repository's README):

- Input: a YouTube comment (`yt_comment`), with the video title and description (`yt_title`, `yt_description`) available as context.
- Labels (`hate_speech` column): `no` (non-hateful or supportive), `yes_implicit` (implicit hate), `yes_explicit` (explicit hate).
- Official metric: macro-F1 over the three labels — the organisers' `Evaluation Scripts/task_b_evaluation.py` calls `f1_score(..., labels=["no", "yes_explicit", "yes_implicit"], average="macro", zero_division=0)`.
- No rules on external data or pretrained models are stated on the organisers' task page or data README (checked 2026-12-07).

**Discrepancy with this repository.** The existing English baselines do not use the three official labels. They map `no → 0 (not hate)` and `yes_implicit`, `yes_explicit → 1 (hate)` and report **binary** macro-F1. Their scores (e.g. 0.7320) are therefore not official Subtask B scores.

**Decision (project member, 2026-12-07):** to compare directly with the existing baselines, these transformer experiments use the **same binary mapping**. The original three-class labels are kept in the extracted dataset so a three-class run can be added later. Results in this report are binary macro-F1 and must not be compared with official three-class Subtask B scores.

## 3. Existing English baselines (inspected, not modified)

Source: `notebooks/ENG/02_TaskB_Preprocessing.ipynb` and `notebooks/ENG/03_TaskB_Baseline_Modeling.ipynb`.

| Item | Baselines |
|---|---|
| Data | `StereoQueerEval_training/StereoQueerEval_EN_training.tsv` (2,989 rows) |
| Input text | `yt_comment` only; lowercased, URLs/mentions/placeholders removed, non-alphanumeric characters removed |
| Labels | binary: `no` → 0; `yes_implicit`, `yes_explicit` → 1 |
| Split | stratified on the binary label; 60/20/20 via two `train_test_split` calls, `random_state=42` → 1,793 / 598 / 598 |
| Split files | written to the git-ignored `outputs/` folder, not committed; the split is reproduced deterministically (see §4) |
| Model selection | hyperparameter (`C` or `alpha`) chosen by validation macro-F1; the chosen model is then refit on train + validation |
| Metric | `f1_score(average="macro")` on the two classes; accuracy; ROC-AUC |

Reported test results (copied from the notebook's saved outputs):

| Model | Features | Val macro-F1 | Test accuracy | Test macro-F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|
| Logistic Regression | word + char TF-IDF | 0.686 | 0.732 | 0.732 | 0.812 |
| Linear SVM | word + char TF-IDF | 0.685 | 0.732 | 0.732 | 0.812 |
| Complement Naive Bayes | word TF-IDF | 0.682 | 0.711 | 0.711 | 0.796 |
| Logistic Regression | word TF-IDF | 0.662 | 0.707 | 0.706 | 0.774 |
| Linear SVM | word TF-IDF | 0.668 | 0.697 | 0.696 | 0.769 |

Limitations noted in the baselines (documented, not changed):

- The model exported to `models/english/` was chosen by highest **test** macro-F1 among the five models. Within each model family, hyperparameters were chosen on validation only.
- Baseline final models are refit on train + validation; the transformers in this work train on train only and use validation for early stopping (see §6).
- Macro precision and macro recall were not saved as numbers; they are recomputed in §4 from a re-run of the baseline code on the reproduced split.

## 4. Dataset extraction

*In progress (Stage 2).*

## 5. Colab setup and reproduction

*Planned (Stage 3).*

## 6. Training configuration

*Planned (Stages 4–5).*

## 7. Results

*Planned. No transformer results exist yet.*

## 8. Error analysis

*Planned.*

## 9. Limitations

*Planned.*
