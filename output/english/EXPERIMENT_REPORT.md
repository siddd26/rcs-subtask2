# English Transformer Experiments – StereoQueerEval Subtask B (binary setup)

Work by Manthan (originally on branch `Manthan`; files reorganized into `notebooks/`, `output/english/` and `models/english/` on 2026-12-09). This work adds four fine-tuned transformer models for English and compares them with the existing English baselines in `notebooks/ENG/`. No existing baseline file, model or result is changed.

**Status (2026-12-09)**

| Part | State |
|---|---|
| Repository, task and baseline inspection | done |
| English dataset extraction; baseline split reproduced and verified | done |
| One notebook per model (4) plus a comparison / error-analysis notebook | done; code checked end to end with tiny test models on CPU |
| First GPU run (Twitter RoBERTa and DeBERTa-v3, earlier combined notebook, Kaggle) | done; superseded, kept in §7.1 |
| GPU runs of the four per-model notebooks (Kaggle, Tesla T4, 3 seeds each) | done; results in `twitter_roberta/`, `deberta_v3/`, `hatebert/`, `mdeberta_v3/` |
| Comparison, significance tests and error analysis (`05`, run locally on CPU) | done; results in `comparison/`, discussed in §7–§8 |

All numbers in §7–§8 come from the committed result files.

**Summary.** On the 598 test comments (binary macro-F1), the fine-tuned transformers score 0.715–0.783 per seed against 0.732 for the best baseline. Chosen by validation macro-F1 (the only fair selection criterion), the best single run is DeBERTa-v3-base seed 42: validation 0.7466, test **0.7367**, only +0.005 over the baseline. The highest seed-42 test score is Twitter RoBERTa's (0.7688, +0.037), but its 95% bootstrap interval for the difference still includes zero (−0.004 to +0.078; McNemar p = 0.069). No transformer is significantly better than the baseline at this test size. Compared with the baseline, all four transformers (seed 42) find more `yes_explicit` comments, three of four find more `yes_implicit` comments, and all four misclassify more `no` comments as hate (§8).

## 1. Objective

Measure whether pretrained transformers improve on the existing English TF-IDF baselines when evaluated on **the same test records, the same label mapping, and the same metric**:

1. `cardiffnlp/twitter-roberta-base-hate-latest` — a RoBERTa model pretrained on social-media text and already fine-tuned for English hate speech, so it starts close to the task domain.
2. `microsoft/deberta-v3-base` — a strong general-purpose English encoder with no hate-speech training, which shows what a general model learns from our data alone.
3. `GroNLP/hateBERT` — BERT-base further pre-trained (masked language modelling, no labels) on Reddit posts from communities banned for offensive or hateful content: domain-adapted pre-training without a classification head.
4. `microsoft/mdeberta-v3-base` — the multilingual DeBERTa-v3. The shared task is multilingual; this shows how much a multilingual model loses on English compared with the English-only DeBERTa-v3.

Models 1–2 were suggested to the project member by Google AI; models 3–4 were requested by the project member on 2026-12-08. Together they compare a model fine-tuned for hate speech, a model pre-trained on hateful text, a general English model and a multilingual model.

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

Notebooks: `notebooks/`. They are generated from `build_notebooks.py` in the same folder (edit the builder, then run `python notebooks/english_hf_build_notebooks.py`), so the four model notebooks share identical data, split, configuration and evaluation code; only the model differs.

| Notebook | Model | GPU | Writes to `output/english/…` | Download |
|---|---|---|---|---|
| `english_hf_01_twitter_roberta.ipynb` | `cardiffnlp/twitter-roberta-base-hate-latest` | yes | `twitter_roberta/` | `twitter_roberta_results.zip` |
| `english_hf_02_deberta_v3.ipynb` | `microsoft/deberta-v3-base` | yes | `deberta_v3/` | `deberta_v3_results.zip` |
| `english_hf_03_hatebert.ipynb` | `GroNLP/hateBERT` | yes | `hatebert/` | `hatebert_results.zip` |
| `english_hf_04_mdeberta_v3.ipynb` | `microsoft/mdeberta-v3-base` | yes | `mdeberta_v3/` | `mdeberta_v3_results.zip` |
| `english_hf_05_comparison_error_analysis.ipynb` | all of the above + baselines | no | `comparison/` | `comparison_results.zip` |

Each model notebook runs on Colab, on Kaggle, or on a local GPU, and detects which. Training always uses one GPU (`CUDA_VISIBLE_DEVICES=0`), so the batch size is the same everywhere. Mixed precision is fp16 on a T4 and bf16 on A100/L4. To save GPU time, set `SEEDS = [42]` first and add seeds 43 and 44 later; finished runs are skipped. The model notebooks are independent and can run at the same time (for example as separate Kaggle notebooks). Run `05` last.

**Colab**

1. Open a notebook from GitHub, e.g. <https://colab.research.google.com/github/siddd26/rcs-subtask2/blob/main/notebooks/english_hf_01_twitter_roberta.ipynb>.
2. `Runtime → Change runtime type → T4 GPU` (L4/A100 are faster and use bf16).
3. `Runtime → Run all`. The notebook installs `transformers==4.57.6` (the version in `requirements.txt`), `accelerate`, `sentencepiece` and `protobuf`; mounts Google Drive; clones branch `main` (`REPO_BRANCH`) without Git LFS files; and fails early if no GPU is present.
4. If cloning fails (for example a private repository), upload `data/english/`, `model_manager.py`, `notebooks/Dutch/results/bertje_subtask_B/experiment_config.json` and `output/english/{metrics,predictions}/` to `MyDrive/rcs_english_transformers/repo_inputs/` with the same relative paths.
5. Outputs go to `MyDrive/rcs_english_transformers/output/english/<model>/`, and checkpoints go to `.../checkpoints/`. After a disconnect, choose Run all again: finished runs are loaded, and an unfinished run resumes from its last epoch checkpoint. On Colab all notebooks share the Drive folder, so `05` finds the model results there.
6. The last cell zips that model's results for download. Copy them into `output/english/<model>/` to commit them. Model weights stay on Drive and are not committed.

**Kaggle** (free GPU when Colab has none)

1. Kaggle → `Create → New Notebook → File → Import Notebook`, and import one notebook file from the GitHub branch (one Kaggle notebook per model notebook).
2. In the notebook's right-hand panel: `Session options → Accelerator → GPU T4 x2`, and `Internet → On`. Internet needs a phone-verified account. Don't choose P100: current PyTorch builds no longer support it, and the notebook stops with a message.
3. `Save Version → Save & Run All (Commit)`. It runs in the background for up to 12 hours; outputs are kept in `/kaggle/working`.
4. Download `<model>_results.zip` from the version's **Output** tab.
5. Interrupted run: add the previous version's output as input (`Add Input → Your Work`) and run again. Finished runs are copied over and skipped.
6. Comparison: import `english_hf_05_comparison_error_analysis.ipynb`, add the four model notebooks' outputs as input (`Add Input → Your Work`), no accelerator needed, and run it.
7. Kaggle allows two GPU sessions at a time. A saved version can stay "Queued" for hours; if so, stop it under Active Events and either save again or open the notebook, choose Run All in an interactive session, then `Save Version → Quick Save` with `Advanced Settings → Save output for this version` so the output stays on the Output tab. Stop the interactive session afterwards; it uses GPU quota while open.
8. Without internet, or with a private repository: upload the files listed in Colab step 4 as a private Kaggle dataset with the same folder layout and add it as input.

**Check before using results.** A real run's `configs/environment.json` shows a GPU name and `"smoke_test": false`. `SMOKE_TEST` mode (tiny random models, a few rows) produces `SMOKE_TEST_NOT_RESULTS.zip`; its scores are meaningless. One such zip, made on a Colab CPU session on 2026-12-08, was received and not used.

**Reused repository components.** Each model notebook imports `model_manager.py` and uses `HateSpeechModelManager` to load each saved model through the project's `hf_bert` handler. It reads the Dutch BERTje settings (`notebooks/Dutch/results/bertje_subtask_B/experiment_config.json`) as base hyperparameters. It writes results in the BERTje formats: `experiment_config.json`, `training_history.json`, `test_metrics.json`, `classification_report.csv`, `confusion_matrix.csv`, and `label_mapping.json` / `preprocessing_config.json` next to the model. `model_manager.py` and `MODEL_REGISTRY` are not modified.

**Code check.** All five notebooks were run end to end on CPU with `SMOKE_TEST=1`, which uses tiny random test models and 64/32/32 rows (one shared temporary folder, so `05` read the four smoke outputs). Every cell ran and every output file was produced. This checks the code only; it says nothing about model quality. The earlier combined notebook was also smoke-tested in a simulated Kaggle setup (repository files supplied as a Kaggle dataset, earlier output attached as input); the per-model notebooks use the same resume code, restricted to their own model folder. GPU-only code (fp16/bf16 selection, the GPU-capability check) and the real GitHub clone on Colab/Kaggle cannot be exercised on CPU.

## 6. Training configuration

All four models use the same settings. Base values are read from the Dutch BERTje run's `experiment_config.json`; the English-specific changes are saved in every run's config.

| Setting | Value | Source |
|---|---|---|
| Input | raw `yt_comment`, no cleaning, no video context | same field as the baselines |
| Labels | `not_hate` = 0 (`no`), `hate` = 1 (`yes_implicit`, `yes_explicit`) | baselines' mapping |
| Learning rate / weight decay | 2e-5 / 0.01 | BERTje |
| Batch size (train / eval) | 16 / 16 | BERTje |
| Mixed precision | fp16 on T4; bf16 on GPUs with native support (compute capability ≥ 8.0: A100, L4) | BERTje used fp16 |
| Main metric | validation macro-F1 | BERTje (`main_metric`) and baselines |
| Max length | **256** (BERTje: 128) | 128 tokens keeps 95.3% (RoBERTa) / 95.6% (DeBERTa) of training comments whole; 256 keeps 99.3% / 99.4%. Each notebook writes its own tokenizer's coverage to `configs/<model>_token_lengths.json` |
| Epochs | up to **5**, best epoch by validation macro-F1, early stopping after 2 epochs without improvement (BERTje: 3, no early stopping) | |
| Warm-up | **10%** of steps, linear decay (BERTje: none) | |
| Class weights | none | training classes are 47/53 (ratio 1.12) |
| Seeds | 42 (primary, fixed in advance), 43, 44 | 42 = baselines and BERTje |

**Model A: `cardiffnlp/twitter-roberta-base-hate-latest`.** Model card and `config.json` (checked 2026-12-07): `twitter-roberta-base-2022-154m` fine-tuned for **binary** hate speech on 13 English datasets. It has a 2-label head, `0 = NOT-HATE`, `1 = HATE`, a RoBERTa BPE tokenizer with a 512-token limit, and licence CC-BY-4.0. The card gives no preprocessing instructions. Generic hate labels are not the StereoQueerEval annotation, so the model is fine-tuned on our training split. Its head's label order matches ours, so the notebook confirms this at run time and starts from the pretrained head. The pretrained head is also scored **without fine-tuning** as a reference; no tuning is involved, so scoring it on test does not leak.

**Model B: `microsoft/deberta-v3-base`.** Model card and `config.json` (checked 2026-12-07): model type `deberta-v2`, 12 layers, hidden size 768, a 128K-token SentencePiece vocabulary (needs `sentencepiece`), 512 positions, licence MIT. It is a general pretrained encoder with no classification head, so `AutoModelForSequenceClassification` adds a new random 2-class head; the "newly initialized" warning is expected. Settings are identical to Model A. Any setting change made through `MODEL_SPECS[...]["overrides"]` is written to the run's config.

**Model C: `GroNLP/hateBERT`.** Model card and `config.json` (checked 2026-12-08): English BERT-base **uncased** (WordPiece, 30,522 tokens, 512 positions), further pre-trained with masked language modelling on RAL-E, over one million Reddit posts from communities banned for being offensive, abusive or hateful; licence Apache-2.0. The checkpoint is a masked-LM model with no classification head, so a new random 2-class head is added. Its tokenizer lowercases internally; the raw comment is passed in as for the other models.

**Model D: `microsoft/mdeberta-v3-base`.** Model card and `config.json` (checked 2026-12-08): multilingual DeBERTa-v3 (`deberta-v2`, 12 layers, hidden size 768, cased SentencePiece vocabulary of about 250K tokens, trained on CC100), licence MIT. About 86M backbone parameters plus 190M in the embedding layer. No classification head; a new random 2-class head is added.

**Non-finite losses.** DeBERTa-family models can overflow under fp16. If a run under fp16 records a non-finite training or validation loss, `run_experiment` deletes it and retrains that seed in fp32; the run summary records `precision_used` and a warning. Whether this happens is reported in §7 from the run summaries.

Model-specific differences: tokenizer (BPE, SentencePiece, uncased WordPiece, multilingual SentencePiece); starting head (pretrained binary hate head for Model A, random for B–D). Everything else is shared.

## 7. Results

**Runs.** Each model notebook ran on Kaggle (Tesla T4, fp16, `smoke_test: false`, torch 2.11.0+cu130, transformers 4.57.6) on 2026-12-08/09. Notebooks 01–03 ran as saved versions ("Save & Run All"). Notebook 04 (mDeBERTa) was stuck in Kaggle's queue for hours, so it was run in an interactive GPU session with Run All, and its output was then saved with a Quick Save version; the code was identical. Every `environment.json` records the GPU and `"smoke_test": false`. All 12 runs finished in fp16; no run needed the fp32 fallback. Training took 54–214 s per run on the T4.

**Checks on the downloaded results (2026-12-09).** Every test prediction file has the same 598 IDs and binary labels as the baseline prediction file. Macro-F1 recomputed from each prediction file equals the reported value. Each seed-42 model, reloaded through `model_manager` (`hf_bert` handler, fp32), gave the same label as the notebook on 50 of 50 test comments (largest difference in hate score: RoBERTa 0.0036, DeBERTa 0.0018, HateBERT 0.0018, mDeBERTa 0.0155; the notebook used fp16). The warnings recorded in the run summaries are library deprecation notices (`datetime.utcnow`, `torch.jit.script`, `hf_xet`), fork and unclosed-socket notices from the notebook kernel; none concern training or evaluation. The first run in each notebook (seed 42) records more of them (2–93, e.g. 39 for DeBERTa) because warnings from the model download and setup are counted with it; seeds 43 and 44 record 2–7.

Test set: 598 comments; binary macro averaging. From `comparison/metrics/comparison_test.md`:

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro F1 |
|---|---:|---:|---:|---:|
| Baseline: Logistic Regression (word + char TF-IDF) — exported `model_ENG.joblib` | 0.7324 | 0.7319 | 0.7325 | **0.7320** |
| Baseline: Linear SVM (word + char TF-IDF) | 0.7324 | 0.7317 | 0.7321 | 0.7319 |
| Baseline: Complement Naive Bayes (word TF-IDF) | 0.7107 | 0.7116 | 0.7121 | 0.7106 |
| Baseline: Logistic Regression (word TF-IDF) | 0.7074 | 0.7064 | 0.7065 | 0.7065 |
| Baseline: Linear SVM (word TF-IDF) | 0.6973 | 0.6964 | 0.6964 | 0.6964 |
| Twitter RoBERTa, pretrained head (no fine-tuning) | 0.5368 | 0.7013 | 0.5608 | 0.4539 |
| Twitter RoBERTa, fine-tuned, seed 42 | 0.7709 | 0.7720 | 0.7680 | **0.7688** |
| Twitter RoBERTa, fine-tuned, mean ± sd (3 seeds) | 0.7637 ± 0.0186 | 0.7653 ± 0.0165 | 0.7605 ± 0.0202 | 0.7611 ± 0.0202 |
| DeBERTa-v3-base, seed 42 | 0.7391 | 0.7397 | 0.7360 | **0.7367** |
| DeBERTa-v3-base, mean ± sd (3 seeds) | 0.7620 ± 0.0218 | 0.7628 ± 0.0224 | 0.7619 ± 0.0245 | 0.7611 ± 0.0231 |
| HateBERT, seed 42 | 0.7358 | 0.7363 | 0.7326 | **0.7333** |
| HateBERT, mean ± sd (3 seeds) | 0.7430 ± 0.0063 | 0.7429 ± 0.0057 | 0.7408 ± 0.0071 | 0.7413 ± 0.0069 |
| mDeBERTa-v3-base, seed 42 | 0.7174 | 0.7165 | 0.7158 | **0.7161** |
| mDeBERTa-v3-base, mean ± sd (3 seeds) | 0.7168 ± 0.0010 | 0.7193 ± 0.0062 | 0.7179 ± 0.0038 | 0.7160 ± 0.0008 |

Per seed (validation macro-F1 chooses the epoch; test is reported once). Source: `<model>/metrics/<model>_all_seeds.csv`.

| Model | Seed 42 val / test (best epoch) | Seed 43 val / test (best epoch) | Seed 44 val / test (best epoch) | Mean val |
|---|---|---|---|---:|
| Twitter RoBERTa | 0.7370 / 0.7688 (3) | 0.7210 / 0.7763 (2) | 0.7153 / 0.7382 (1) | 0.7244 |
| DeBERTa-v3-base | 0.7466 / 0.7367 (4) | 0.7408 / 0.7826 (4) | 0.7273 / 0.7640 (4) | 0.7382 |
| HateBERT | 0.7383 / 0.7333 (4) | 0.7431 / 0.7459 (5) | 0.7386 / 0.7446 (5) | 0.7400 |
| mDeBERTa-v3-base | 0.7011 / 0.7161 (3) | 0.6944 / 0.7152 (5) | 0.7003 / 0.7168 (4) | 0.6986 |

Twitter RoBERTa seeds 43 and 44 stopped early (after 4 and 3 epochs); all other runs trained 5 epochs.

**Significance (seed 42 vs the exported baseline).** `comparison/metrics/significance_vs_best_baseline.csv`: exact McNemar test on the 598 paired predictions and a paired bootstrap 95% interval (2,000 resamples) for the macro-F1 difference.

| Model (seed 42) | Macro-F1 difference | Bootstrap 95% CI | Only transformer correct / only baseline correct | McNemar p |
|---|---:|---|---|---:|
| Twitter RoBERTa | +0.0368 | −0.0042 to +0.0783 | 85 / 62 | 0.069 |
| DeBERTa-v3-base | +0.0046 | −0.0401 to +0.0476 | 88 / 84 | 0.819 |
| HateBERT | +0.0013 | −0.0377 to +0.0414 | 73 / 71 | 0.934 |
| mDeBERTa-v3-base | −0.0160 | −0.0582 to +0.0252 | 75 / 84 | 0.526 |

**Reading the results.**

- **No transformer is significantly better than the TF-IDF baseline** on this test set: every bootstrap interval includes zero. Twitter RoBERTa comes closest (+0.037, p = 0.069).
- **Model choice must use validation, not test.** By validation macro-F1, the seed-42 ranking is DeBERTa-v3 (0.7466) > HateBERT (0.7383) > Twitter RoBERTa (0.7370) > mDeBERTa (0.7011); the 3-seed validation means rank HateBERT (0.7400) and DeBERTa (0.7382) first. The validation-chosen model (DeBERTa seed 42) scores 0.7367 on test. Reporting Twitter RoBERTa's 0.7688 as "the result" would be choosing on test.
- **Seed variance is large.** For Twitter RoBERTa and DeBERTa the test score moves by about 0.04 between seeds (sd 0.020 and 0.023), as much as the gap to the baseline. Validation and test do not rank the seeds the same way (DeBERTa seed 42 is best on validation and worst on test), so single-seed differences between transformers are not reliable.
- **HateBERT** is the most stable (sd 0.007) and best on mean validation score, but its test mean (0.7413) is only about 0.01 above the baseline.
- **mDeBERTa** is consistently the weakest transformer (test 0.715–0.717), below the English-only DeBERTa-v3 by 0.045 on mean test score and slightly below the baseline.
- **Twitter RoBERTa's pretrained hate head without fine-tuning** scores 0.4539: it labels almost everything not hate (recall on hate 0.139, precision 0.898). Its generic hate concept does not match this dataset's annotation; fine-tuning is needed.

Each model folder holds, per run: epoch log (`logs/`), validation and test predictions with IDs (`predictions/`), classification report and confusion matrix (`metrics/`, `figures/`), training curves (`figures/`), configuration (`configs/`), and warnings, precision used and timing (`metrics/<run>_summary.json`).

### 7.1 Preliminary run with the earlier combined notebook

Before the per-model notebooks existed, the earlier combined notebook (`notebooks/english_transformer_experiments.ipynb`, commit `d401f49`, since replaced) was run once on Kaggle (2026-12-08, Tesla T4, fp16, not smoke mode, 843 s). Its output files were not downloaded, so the numbers below are read from that run's log, not from committed files. They are listed for transparency and are superseded by the per-model runs above, which use the same code, split and settings. GPU runs are not bit-exact: the per-model runs differ from these by at most 0.0051 on test (largest: DeBERTa seed 42, 0.7418 → 0.7367).

| Run | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Twitter RoBERTa, pretrained head (no fine-tuning) | 0.4393 | 0.4539 |
| Twitter RoBERTa, seed 42 / 43 / 44 | 0.7371 / 0.7193 / 0.7153 | 0.7708 / 0.7780 / 0.7382 |
| DeBERTa-v3-base, seed 42 / 43 / 44 | 0.7448 / 0.7330 / 0.7264 | 0.7418 / 0.7786 / 0.7686 |

In that run both saved seed-42 models gave the same labels as the notebook on 50 of 50 test comments when loaded through `model_manager`. Reloading the saved DeBERTa tokenizer printed a warning about an incorrect regex pattern (suggesting `fix_mistral_regex`); predictions still matched. The pretrained Twitter RoBERTa head, without fine-tuning, recalled only 13.9% of hate comments.

## 8. Error analysis

All on the 598 test comments, seed-42 models vs the exported baseline. Files under `comparison/error_analysis/`.

**Accuracy by original three-class label** (`accuracy_by_original_label.csv`; for `yes_*` this is the share predicted hate):

| Original label | n | Baseline | Twitter RoBERTa | DeBERTa-v3 | HateBERT | mDeBERTa |
|---|---:|---:|---:|---:|---:|---:|
| `no` | 282 | **0.734** | 0.716 | 0.681 | 0.677 | 0.688 |
| `yes_explicit` | 166 | 0.801 | **0.892** | 0.867 | 0.880 | 0.831 |
| `yes_implicit` | 150 | 0.653 | **0.740** | 0.707 | 0.687 | 0.647 |

- Implicit hate is the hardest hate class for every model: 26–35% of `yes_implicit` comments are missed, against 11–20% of `yes_explicit`.
- The transformers gain on hate comments and lose on `no` comments. Each predicts hate more often than the baseline (seed-42 confusion matrices: 80–91 false positives against 57–81 false negatives).

**Error rate by stereotype annotation** (`error_rate_by_stereotype_and_label.csv`). Comments annotated as stereotypes but labelled `no` (n = 50) are the most error-prone group: 36–52% wrong (baseline 36%, mDeBERTa 52%, DeBERTa 48%). Among explicit hate, stereotype comments are easier for the transformers (10–19% wrong) than for the baseline (20%). Implicit hate without a stereotype (n = 68) is missed 26–38% of the time by all models.

**Overlap of errors** (`error_overlap.csv`, baseline + four transformers). 278 comments are correct for all five models and 34 are wrong for all five. 38 comments are wrong only for the baseline, while 15 are right for the baseline and wrong for all four transformers. Many remaining errors are made by just one transformer (e.g. 28 only DeBERTa, 24 only mDeBERTa), which agrees with the large seed variance in §7.

**Manual reading of the 34 comments every model gets wrong** (by the author of this report, from `manual_review_misclassified.tsv`; the `error_category` / `notes` columns there are left empty for the group's own coding). These are observations on 34 comments, not measured rates:

- 19 are labelled `no` and predicted hate. Most are opinions on topics that also appear in hateful comments: transgender athletes in sport, hormone treatment for minors, religious views on homosexuality. The models score most of them as hate with high confidence (Twitter RoBERTa hate score above 0.85 for 14 of the 19). Topic words seem to drive these errors more than the stance. A few are very short and need the video for meaning (a one-word comment, "That's not right"), so the comment alone does not decide the label.
- 15 are labelled hate (11 `yes_implicit`, 4 `yes_explicit`) and predicted not hate, mostly with low hate scores. Several hide the hostility in a question, apparent concern or a reference to a public figure, so it needs background knowledge or the video context. Some read as possibly sarcastic, and in a few the hateful reading is not visible from the comment alone; these may be ambiguous gold labels.
- Video title and description are not used as input (§9). Several of these errors look context-dependent, so adding that context is a plausible next experiment, but this analysis does not show that it would help.

Each model folder also has its own `error_analysis/<run>_test_misclassified.tsv` (all seeds) and accuracy by original label (seed 42).

## 9. Limitations

- **Not the official task.** Binary macro-F1 merges implicit and explicit hate. These scores cannot be compared with official Subtask B (three-class) results, including the Dutch BERTje score of 0.5331. A three-class run would need only the label mapping changed; the original labels are kept in `english_subtask2.tsv`. *(Added 2026-12-09: three-class runs are now in [`three_class/README.md`](three_class/README.md).)*
- **Small test set.** 598 comments. One seed and one split give a noisy estimate, so the notebook reports three seeds and bootstrap intervals.
- **Unequal training data use.** Baselines are refit on train + validation (2,391 comments); the transformers train on train only (1,793) and use validation to choose the epoch. This favours the baselines slightly.
- **Different preprocessing.** Baselines use lowercased text without punctuation; the transformers use raw text, since cased models and punctuation can carry signal. This is a deliberate model-specific choice.
- **No video context.** Title and description are not used, to match the baselines, although the official task offers them as context.
- **Baseline selection on test.** The group's exported baseline was chosen among five models by test macro-F1. This report compares against it and against all five, and does not choose the transformer configuration by test score.
- **mDeBERTa is evaluated on English only.** Its result says nothing about the other languages of the shared task.
- **HateBERT is uncased.** It loses capitalisation, which the cased models can use.
- **Twitter RoBERTa's prior training data** is unrelated to StereoQueerEval. It may overlap in style but not in annotation scheme; its "hate" concept is broader or narrower than this dataset's in ways not measured here.
- **Determinism.** GPU training is not bit-exact; re-runs can differ slightly.
- **Data terms.** The release terms forbid redistributing the raw dataset. `data/english/english_subtask2.tsv` (and the existing `StereoQueerEval_training/`) contain the full text; check the repository's visibility before pushing.

## 10. Reproduction

Local (CPU, a few seconds), from the repository root with the packages in `requirements.txt`:

```powershell
python data/english/prepare_english_subtask2.py   # rewrites data/english/* (identical output)
python data/english/verify_baseline_split.py      # re-runs baselines; exit code 0 = split verified
```

GPU: run the four model notebooks in `notebooks/`, then `english_hf_05_comparison_error_analysis.ipynb`, as described in §5. Code check without a GPU, from `notebooks/` (tiny random models, CPU, a few minutes per notebook; `SMOKE_WORK_ROOT` lets `05` find the other four notebooks' smoke outputs):

```powershell
$env:SMOKE_TEST = "1"; $env:SMOKE_WORK_ROOT = "$env:TEMP\smoke_en"; foreach ($nb in "english_hf_01_twitter_roberta","english_hf_02_deberta_v3","english_hf_03_hatebert","english_hf_04_mdeberta_v3","english_hf_05_comparison_error_analysis") { jupyter nbconvert --to notebook --execute "$nb.ipynb" --output "smoke_$nb.ipynb" }
```

Remove the `smoke_*.ipynb` files afterwards; smoke-test outputs go to the temporary folder, not the repository.

## 11. Files added (current locations)

```text
data/english/                      extracted dataset, split IDs, summary, prepare/verify scripts
notebooks/english_hf_build_notebooks.py, english_hf_01–04 model notebooks, english_hf_05 comparison notebook
models/english/deberta_v3_base_binary/   selected model: config, tokenizer, labels (weight file in GitHub Release english-deberta-v3-v1; see its README)
output/english/
  EXPERIMENT_REPORT.md             this report
  metrics/baselines_reproduced.json
  predictions/baseline_*_test_predictions.tsv
  twitter_roberta/ deberta_v3/ hatebert/ mdeberta_v3/   GPU results (Kaggle), one folder per model
      metrics/ logs/ predictions/ figures/ error_analysis/ configs/ artifact_index.csv
  comparison/                      output of 05: comparison table, significance tests, error analysis
```

Model checkpoints are not committed. For these runs the seed-42 models were saved on Kaggle under `/kaggle/working/checkpoints/<model>_seed42/best_model/` (part of each Kaggle notebook version's output); with Colab they go to `MyDrive/rcs_english_transformers/checkpoints/`.
