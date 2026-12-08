# English Transformer Experiments – StereoQueerEval Subtask B (binary setup)

Branch: `Manthan`. This work adds two fine-tuned transformer models for English and compares them with the existing English baselines in `notebooks/ENG/`. No existing baseline file, model or result is changed.

**Status (2026-12-07)**

| Part | State |
|---|---|
| Repository, task and baseline inspection | done |
| English dataset extraction; baseline split reproduced and verified | done |
| Colab notebook for both models, comparison and error analysis | done; code checked end to end with tiny test models on CPU |
| GPU training and evaluation of both models | **not run yet** — run the notebook in Colab |
| Results table, significance tests and error discussion | **pending** the Colab run |

Nothing in §7–§8 is a measured transformer result until that run is done.

## 1. Objective

Measure whether two pretrained transformers improve on the existing English TF-IDF baselines when evaluated on **the same test records, the same label mapping, and the same metric**:

1. `cardiffnlp/twitter-roberta-base-hate-latest` — a RoBERTa model pretrained on social-media text and already fine-tuned for English hate speech, so it starts close to the task domain.
2. `microsoft/deberta-v3-base` — a strong general-purpose English encoder with no hate-speech training, which shows what a general model learns from our data alone.

Both models were suggested to the project member by Google AI. Testing a domain-adapted model and a general model shows whether prior hate-speech training helps on this data.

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
- Macro precision and macro recall were not saved in the notebook. They come from a re-run of the baseline code on the reproduced split (§4), which matched every saved test score:

| Model | Selected C/alpha | Val macro-F1 | Test accuracy | Test macro-P | Test macro-R | Test macro-F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (word + char TF-IDF) | 1 | 0.6861 | 0.7324 | 0.7319 | 0.7325 | 0.7320 | 0.8123 |
| Linear SVM (word + char TF-IDF) | 0.1 | 0.6846 | 0.7324 | 0.7317 | 0.7321 | 0.7319 | 0.8120 |
| Complement Naive Bayes (word TF-IDF) | 0.5 | 0.6817 | 0.7107 | 0.7116 | 0.7121 | 0.7106 | 0.7960 |
| Logistic Regression (word TF-IDF) | 10 | 0.6624 | 0.7074 | 0.7064 | 0.7065 | 0.7065 | 0.7737 |
| Linear SVM (word TF-IDF) | 1 | 0.6677 | 0.6973 | 0.6964 | 0.6964 | 0.6964 | 0.7689 |

## 4. Dataset extraction

Details: `data/english/DATASET_SUMMARY.md`.

- Source: `StereoQueerEval_training/StereoQueerEval_EN_training.tsv` — already English-only. **2,989 rows** (the "about 2,000" estimate was low), 2,989 unique IDs and comments, no empty fields, no duplicates, no non-English IDs.
- Labels: `no` 1,407 (47.1%), `yes_explicit` 810 (27.1%), `yes_implicit` 772 (25.8%) → binary 1,407 not hate / 1,582 hate.
- `data/english/prepare_english_subtask2.py` writes `english_subtask2.tsv` (original columns unchanged + `hate_speech_bin` + `split`) and `english_split_assignments.tsv`. No rows dropped; no text changed.
- The split is the baselines' split, reproduced from their code: train 1,793 / validation 598 / test 598. `data/english/verify_baseline_split.py` re-ran all five baselines on it and matched every saved test score, and the exported `models/english/model_ENG.joblib` (loaded via `model_manager`) predicts all 598 test records identically to the re-run, so the transformers are evaluated on **exactly the same 598 test records**.

## 5. Colab / Kaggle setup and reproduction

Notebook: `notebooks/english_transformer_experiments.ipynb`. It runs on Colab, on Kaggle, or on a local GPU, and detects which. Training always uses one GPU (`CUDA_VISIBLE_DEVICES=0`), so the batch size is the same everywhere. Mixed precision is fp16 on a T4 and bf16 on A100/L4. To save GPU time, set `SEEDS = [42]` first and add seeds 43 and 44 later; finished runs are skipped.

**Colab**

1. Open the notebook from GitHub: <https://colab.research.google.com/github/siddd26/rcs-subtask2/blob/Manthan/notebooks/english_transformer_experiments.ipynb>.
2. `Runtime → Change runtime type → T4 GPU` (L4/A100 are faster and use bf16).
3. `Runtime → Run all`. The notebook installs `transformers==4.57.6` (the version in `requirements.txt`), `accelerate`, `sentencepiece` and `protobuf`; mounts Google Drive; clones branch `Manthan` without Git LFS files; and fails early if no GPU is present.
4. If cloning fails (for example a private repository), upload `data/english/`, `model_manager.py`, `notebooks/Dutch/results/bertje_subtask_B/experiment_config.json` and `results/english_transformers/{metrics,predictions}/` to `MyDrive/rcs_english_transformers/repo_inputs/` with the same relative paths.
5. Outputs go to `MyDrive/rcs_english_transformers/results/english_transformers/`, and checkpoints go to `.../checkpoints/`. After a disconnect, choose Run all again: finished runs are loaded, and an unfinished run resumes from its last epoch checkpoint.
6. The last cell zips the results for download. Copy them into `results/english_transformers/` on this branch to commit them. Model weights stay on Drive and are not committed.

**Kaggle** (free GPU when Colab has none)

1. Kaggle → `Create → New Notebook → File → Import Notebook`, and import the notebook file from the GitHub branch.
2. In the notebook's right-hand panel: `Session options → Accelerator → GPU T4 x2`, and `Internet → On`. Internet needs a phone-verified account. Don't choose P100: current PyTorch builds no longer support it, and the notebook stops with a message.
3. `Save Version → Save & Run All (Commit)`. It runs in the background for up to 12 hours; outputs are kept in `/kaggle/working`.
4. Download `english_transformers_results.zip` from the version's **Output** tab.
5. Interrupted run: add the previous version's output as input (`Add Input → Your Work`) and run again. Finished runs are copied over and skipped.
6. Without internet, or with a private repository: upload the files listed in Colab step 4 as a private Kaggle dataset with the same folder layout and add it as input.

**Check before using results.** A real run's `configs/environment.json` shows a GPU name and `"smoke_test": false`. `SMOKE_TEST` mode (tiny random models, a few rows) produces `SMOKE_TEST_NOT_RESULTS.zip`; its scores are meaningless. One such zip, made on a Colab CPU session on 2026-12-08, was received and not used.

**Reused repository components.** The notebook imports `model_manager.py` and uses `HateSpeechModelManager` to load each saved model through the project's `hf_bert` handler. It reads the Dutch BERTje settings (`notebooks/Dutch/results/bertje_subtask_B/experiment_config.json`) as base hyperparameters. It writes results in the BERTje formats: `experiment_config.json`, `training_history.json`, `test_metrics.json`, `classification_report.csv`, `confusion_matrix.csv`, and `label_mapping.json` / `preprocessing_config.json` next to the model. `model_manager.py` and `MODEL_REGISTRY` are not modified.

**Code check.** The notebook was run end to end on CPU with `SMOKE_TEST=1`, which uses tiny random test models and 64/32/32 rows. Every cell ran and every output file was produced, and the `model_manager` check matched the notebook's predictions on 32 of 32 comments. This checks the code only; it says nothing about model quality. A second smoke test simulated Kaggle: run from outside the repository, with the repository files supplied as a Kaggle dataset and an earlier output attached as input. The notebook found the dataset, copied the three finished runs and skipped retraining them. GPU-only code (fp16/bf16 selection, the GPU-capability check) and the real GitHub clone on Colab/Kaggle cannot be exercised on CPU.

## 6. Training configuration

Both models use the same settings. Base values are read from the Dutch BERTje run's `experiment_config.json`; the English-specific changes are saved in every run's config.

| Setting | Value | Source |
|---|---|---|
| Input | raw `yt_comment`, no cleaning, no video context | same field as the baselines |
| Labels | `not_hate` = 0 (`no`), `hate` = 1 (`yes_implicit`, `yes_explicit`) | baselines' mapping |
| Learning rate / weight decay | 2e-5 / 0.01 | BERTje |
| Batch size (train / eval) | 16 / 16 | BERTje |
| Mixed precision | fp16 on T4; bf16 on GPUs with native support (compute capability ≥ 8.0: A100, L4) | BERTje used fp16 |
| Main metric | validation macro-F1 | BERTje (`main_metric`) and baselines |
| Max length | **256** (BERTje: 128) | 128 tokens keeps 95.3% (RoBERTa) / 95.6% (DeBERTa) of training comments whole; 256 keeps 99.3% / 99.4% |
| Epochs | up to **5**, best epoch by validation macro-F1, early stopping after 2 epochs without improvement (BERTje: 3, no early stopping) | |
| Warm-up | **10%** of steps, linear decay (BERTje: none) | |
| Class weights | none | training classes are 47/53 (ratio 1.12) |
| Seeds | 42 (primary, fixed in advance), 43, 44 | 42 = baselines and BERTje |

**Model A: `cardiffnlp/twitter-roberta-base-hate-latest`.** Model card and `config.json` (checked 2026-12-07): `twitter-roberta-base-2022-154m` fine-tuned for **binary** hate speech on 13 English datasets. It has a 2-label head, `0 = NOT-HATE`, `1 = HATE`, a RoBERTa BPE tokenizer with a 512-token limit, and licence CC-BY-4.0. The card gives no preprocessing instructions. Generic hate labels are not the StereoQueerEval annotation, so the model is fine-tuned on our training split. Its head's label order matches ours, so the notebook confirms this at run time and starts from the pretrained head. The pretrained head is also scored **without fine-tuning** as a reference; no tuning is involved, so scoring it on test does not leak.

**Model B: `microsoft/deberta-v3-base`.** Model card and `config.json` (checked 2026-12-07): model type `deberta-v2`, 12 layers, hidden size 768, a 128K-token SentencePiece vocabulary (needs `sentencepiece`), 512 positions, licence MIT. It is a general pretrained encoder with no classification head, so `AutoModelForSequenceClassification` adds a new random 2-class head; the "newly initialized" warning is expected. Settings are identical to Model A. If a run under fp16 records a non-finite loss, the notebook saves a warning in that run's summary. Any setting change made through `MODEL_SPECS["deberta_v3"]["overrides"]` is written to the run's config.

Model-specific differences: tokenizer (BPE vs SentencePiece); starting head (pretrained binary hate head vs random). Everything else is shared.

## 7. Results

**No transformer results yet.** The notebook has not been run on a GPU. Only measured numbers will be entered here, taken from `metrics/comparison_test.md` after the Colab run.

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro F1 |
|---|---:|---:|---:|---:|
| Baseline: Logistic Regression (word + char TF-IDF) — exported `model_ENG.joblib` | 0.7324 | 0.7319 | 0.7325 | 0.7320 |
| Baseline: Linear SVM (word + char TF-IDF) | 0.7324 | 0.7317 | 0.7321 | 0.7319 |
| Twitter RoBERTa, pretrained head (no fine-tuning) | *not run* | | | |
| Twitter RoBERTa, fine-tuned (seed 42; mean ± sd over 3 seeds) | *not run* | | | |
| DeBERTa-v3-base, fine-tuned (seed 42; mean ± sd over 3 seeds) | *not run* | | | |

All scores are on the same 598 test records with binary macro averaging. The notebook also writes:

- `metrics/significance_vs_best_baseline.csv`: an exact McNemar test plus a paired bootstrap 95% interval (2,000 resamples) for the macro-F1 difference between each seed-42 transformer and the exported baseline. With 598 test comments, differences of about 0.02 macro-F1 may not be distinguishable from noise, so the interval matters more than the point estimate.
- Per run: epoch log (`logs/`), validation and test predictions with IDs (`predictions/`), classification report and confusion matrix (`metrics/`, `figures/`), training curves (`figures/`), configuration (`configs/`), and warnings and timing (`metrics/<run>_summary.json`).

## 8. Error analysis

*Planned; requires the Colab results.* The notebook writes:

- `error_analysis/accuracy_by_original_label.csv`: recall on `yes_implicit` vs `yes_explicit` comments. The binary setup hides this distinction, but it is likely where errors concentrate (BERTje's Dutch recall on `yes_implicit` was 0.26).
- `error_analysis/error_rate_by_stereotype_and_label.csv`: errors split by the `stereotype` annotation. In this dataset, 356 non-stereotype comments are implicit hate and 260 stereotype comments are labelled `no`.
- `error_analysis/error_overlap.csv`: which comments each model, and the best baseline, gets wrong.
- `error_analysis/manual_review_misclassified.tsv`: every comment misclassified by at least one transformer, with all models' predictions and empty `error_category` / `notes` columns for manual coding (explicit hate, implicit hate, stereotype, sarcasm/irony, context-dependent, LGBTQIA+ terminology, ambiguous annotation).

Error categories will be assigned by reading the comments; the notebook does not assign them automatically. A misclassification may also point to an ambiguous gold label. No claim about sarcasm or implicit hate will be made unless these files support it.

## 9. Limitations

- **Not the official task.** Binary macro-F1 merges implicit and explicit hate. These scores cannot be compared with official Subtask B (three-class) results, including the Dutch BERTje score of 0.5331. A three-class run would need only the label mapping changed; the original labels are kept in `english_subtask2.tsv`.
- **Small test set.** 598 comments. One seed and one split give a noisy estimate, so the notebook reports three seeds and bootstrap intervals.
- **Unequal training data use.** Baselines are refit on train + validation (2,391 comments); the transformers train on train only (1,793) and use validation to choose the epoch. This favours the baselines slightly.
- **Different preprocessing.** Baselines use lowercased text without punctuation; the transformers use raw text, since cased models and punctuation can carry signal. This is a deliberate model-specific choice.
- **No video context.** Title and description are not used, to match the baselines, although the official task offers them as context.
- **Baseline selection on test.** The group's exported baseline was chosen among five models by test macro-F1. This report compares against it and against all five, and does not choose the transformer configuration by test score.
- **Twitter RoBERTa's prior training data** is unrelated to StereoQueerEval. It may overlap in style but not in annotation scheme; its "hate" concept is broader or narrower than this dataset's in ways not measured here.
- **Determinism.** GPU training is not bit-exact; re-runs can differ slightly.
- **Data terms.** The release terms forbid redistributing the raw dataset. `data/english/english_subtask2.tsv` (and the existing `StereoQueerEval_training/`) contain the full text; check the repository's visibility before pushing.

## 10. Reproduction

Local (CPU, a few seconds), from the repository root with the packages in `requirements.txt`:

```powershell
python data/english/prepare_english_subtask2.py   # rewrites data/english/* (identical output)
python data/english/verify_baseline_split.py      # re-runs baselines; exit code 0 = split verified
```

GPU: run `notebooks/english_transformer_experiments.ipynb` in Colab as described in §5. Code check without a GPU, run from the repository root (tiny random models, CPU, a few minutes):

```powershell
$env:SMOKE_TEST = "1"; jupyter nbconvert --to notebook --execute notebooks/english_transformer_experiments.ipynb --output smoke_check.ipynb
```

Remove `notebooks/smoke_check.ipynb` afterwards; smoke-test outputs go to a temporary folder, not the repository.

## 11. Files added on this branch

```text
data/english/                      extracted dataset, split IDs, summary, prepare/verify scripts
notebooks/english_transformer_experiments.ipynb
results/english_transformers/
  EXPERIMENT_REPORT.md             this report
  metrics/baselines_reproduced.json
  predictions/baseline_*_test_predictions.tsv
  (after the Colab run) metrics/ logs/ predictions/ figures/ error_analysis/ configs/
```

Model checkpoints are stored on Google Drive (`MyDrive/rcs_english_transformers/checkpoints/<model>_seed42/best_model/`) and are not committed.
