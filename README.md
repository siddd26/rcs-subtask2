# Multilingual Hate-Speech Detection

This project develops and integrates language-specific models for hate-speech detection on the StereoQueerEval data, as part of SemEval 2027 Task 8, Subtask 2. A FastAPI endpoint routes each comment to its language model. English (three-class TF-IDF Logistic Regression), Dutch (BERTje), and Farsi (multilingual E5 embeddings with Logistic Regression) are integrated into the API and return the official labels `no`, `yes_explicit` and `yes_implicit`. English also has fine-tuned Hugging Face models (results in `output/english/three_class/`). Italian is still pending.

## Languages and evaluation

The table reports each team's held-out **test macro-F1**. Add the model name and score after evaluating each language. Do not enter a score until the corresponding trained model has been evaluated.

| Language | Code | Model name | Test macro-F1 |
|---|---|---|---:|
| English | EN | Logistic Regression (word + character TF-IDF), three labels: `models/english/model_ENG_3class.joblib` | 0.5854 |
| English (earlier binary model, no longer in the API) | EN | Logistic Regression (word + character TF-IDF), two labels: `models/english/model_ENG.joblib` | 0.7320 (binary) |
| English (Hugging Face, three-class, not in the API) | EN | Twitter RoBERTa (cardiffnlp/twitter-roberta-base-hate-latest), selected by validation; see [English Hugging Face experiments](#english-hugging-face-experiments) | 0.5979 |
| Dutch | NL | BERTje (GroNLP/bert-base-dutch-cased) | 0.5331* |
| Italian | IT | To be added |  |
| Farsi (Persian) | FA | Cross-lingual multilingual E5-Large embeddings + Logistic Regression (5-fold CV macro-F1: 0.5619) |  |

The English scores are the official three-class macro-F1 on the same 598-comment test split, except the earlier binary model's, which is binary macro-F1 (`no` → **Not Hate Speech**, `yes_implicit` / `yes_explicit` → **Hate Speech**) and is not comparable with the others. For reproducible comparisons, record the test split and evaluation method alongside new scores; do not compare scores calculated with different metrics.

The Dutch score is the three-class macro-F1 from `notebooks/Dutch/results/bertje_subtask_B/bertje_test_metrics.json`. The Dutch comparison CSV reports a different value (0.5259); reconcile these results before treating scores across languages as directly comparable. Dutch class labels are `no`, `yes_explicit`, and `yes_implicit`, the same labels as the English model.

The Farsi score shown is five-fold cross-validation on the development set, not a held-out test score. The API uses the saved classifier in `models/farsi/persian_subtask_b_e5_logreg.joblib`, the preprocessing metadata in `models/farsi/persian_subtask_b_config.json`, and the `intfloat/multilingual-e5-large` tokenizer and encoder. They must be available in the Hugging Face cache or downloadable on first use.

## Quick start

### Requirements

- Windows
- Python 3.9
- The project files and model artifacts in this repository

### Install

Run these commands from the repository root in PowerShell:

```powershell
py -3.9 -m venv env
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Start the API

```powershell
python -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the endpoint interactively.

## Make a prediction

Send a `POST` request to `/predict` with comment text. If you know the language, include its code. This is recommended for short or misspelled text:

```json
{
  "text": "i dont respect you at al. and i dont like you",
  "language": "EN"
}
```

You can omit `language` to request automatic detection:

```json
{
  "text": "i dont respect you at al. and i dont like you"
}
```

Automatic detection can be uncertain, particularly for short text, spelling mistakes, or mixed-language comments. For example, the text above may be detected as Catalan (`ca`) instead of English, and the API returns HTTP `422` asking you to pass `language` explicitly:

```json
{
  "detail": "Language detection is uncertain (ca: 0.71). Pass language='EN', 'NL', 'IT', or 'FA' explicitly."
}
```

The detection result and confidence can vary; if the request returns this error, retry with the correct language code.

The response includes the predicted-class confidence and a hate score:

```json
{
  "language": "EN",
  "model": "English Hate Speech Model",
  "prediction": "yes_implicit",
  "confidence": 0.37,
  "hate_score": 0.67
}
```

`confidence` is the probability of the predicted class. `hate_score` is the probability of any hate class, the sum of the `yes_explicit` and `yes_implicit` probabilities (English, Dutch, and Farsi). Because there are three labels, `prediction` can be `no` while `hate_score` is above 0.5 (for example `no` 0.47, the two hate labels 0.53 together); use `prediction` for the label.

Language codes are `EN`, `NL`, `IT`, and `FA`. Automatic detection may ask for a language code if text is too short, ambiguous, or mixed. A model that is not integrated or whose files are missing returns HTTP `503`; invalid or uncertain input returns HTTP `422`. English, Dutch, and Farsi requests can currently be predicted through the API.

## How it works

1. `app.py` validates the request and exposes the `/predict` endpoint.
2. `model_manager.py` detects or accepts the language, loads that language's model on first use, then caches it.
3. The selected model applies its configured preprocessing and returns a label, model name, language code, predicted-class confidence, and hate score when probabilities are available.

The English pipeline uses the English cleaning rules from the notebook and its fitted word/character TF-IDF features with Logistic Regression. The Dutch BERTje model uses the local `GroNLP/bert-base-dutch-cased` tokenizer, maximum length 128, and the original three labels (`no`, `yes_explicit`, and `yes_implicit`). Dutch preprocessing only normalizes whitespace (collapses consecutive whitespace and trims the ends), matching the existing Dutch preprocessing notebook; it preserves casing and punctuation. The Farsi model normalizes Persian characters, prefixes input with `passage: `, mean-pools and L2-normalizes the E5 encoder output, then applies the saved Logistic Regression classifier. Do not apply English cleaning to other languages.

## Add a language model

Before adding a language to `MODEL_REGISTRY` in `model_manager.py`, obtain these details from the model's author:

- The trained model/checkpoint and any separate tokenizer or vectorizer files.
- The model architecture or factory function if the checkpoint contains only a PyTorch state dictionary.
- The original text cleaning, tokenization, and other preprocessing.
- The verified class-ID-to-label mapping.
- The test macro-F1, test split, and model name for the table above.

The manager has handlers for sklearn pipelines, separate sklearn classifiers and vectorizers, the Farsi E5 embedding classifier, Hugging Face sequence classifiers, TorchScript models, and custom PyTorch state dictionaries. The integrated Dutch BERTje checkpoint and tokenizer are stored at `models/dutch/bertje_subtask_B_best/`. The Farsi classifier and model config are stored under `models/farsi/`; the pretrained E5 tokenizer and encoder are resolved by Transformers from the local cache or model hub. Italian should only be added after its model artifacts, preprocessing, and label mapping are verified.

Only load `.pkl` and `.joblib` files from trusted sources because deserializing them can execute code.

## English Hugging Face experiments

Manthan fine-tuned four Hugging Face models on English (Twitter RoBERTa (hate), DeBERTa-v3-base, HateBERT and mDeBERTa-v3-base, three seeds each) on the official labels `no` / `yes_explicit` / `yes_implicit`, scored with the official three-class macro-F1 on the same 598-comment test split as the English baseline:

| Model | Validation (seed 42) | Test (seed 42) | Test, mean ± sd (3 seeds) |
|---|---:|---:|---:|
| **Twitter RoBERTa (selected)** | **0.5781** | 0.5979 | **0.6083 ± 0.0091** |
| DeBERTa-v3-base | 0.5708 | **0.6167** | 0.5985 ± 0.0226 |
| HateBERT | 0.5650 | 0.5766 | 0.5784 ± 0.0049 |
| mDeBERTa-v3-base | 0.5228 | 0.5611 | 0.5671 ± 0.0377 |
| Baseline: TF-IDF Logistic Regression, word, three labels (chosen by validation among the five baselines) | 0.5224 | 0.5433 | – |
| Baseline: TF-IDF Logistic Regression, word + char, three labels (`model_ENG_3class.joblib`) | 0.5113 | 0.5854 | – |

- **Selected model:** Twitter RoBERTa seed 42, chosen by validation; DeBERTa-v3 is close and has the highest seed-42 test score.
- **Compared with the three-class baselines:** against the word baseline (0.5433), DeBERTa-v3 is significantly better (+0.073, McNemar p = 0.0009) and Twitter RoBERTa is +0.055 (McNemar p = 0.18). Against the stronger word + char baseline (0.5854), no transformer is clearly better (DeBERTa-v3 +0.031, bootstrap interval includes zero; Twitter RoBERTa +0.013).
- **Hardest label:** `yes_implicit` (recall 0.35–0.49 for the baselines, 0.37–0.55 for the transformers).
- **Three-class baseline model:** `models/english/model_ENG_3class.joblib` is the three-class counterpart of the earlier binary API model `model_ENG.joblib` (same pipeline, cleaning and procedure, three labels; script `data/english/train_baseline_three_class.py`). It is the English model in `MODEL_REGISTRY`, with `labels` {0: `no`, 1: `yes_explicit`, 2: `yes_implicit`} and `hate_class_ids` [1, 2].
- **Models trained on all labelled data:** all four were retrained once on all 2,989 comments for the official test set (no test score; weights in the GitHub Release [`english-3class-full-v1`](https://github.com/siddd26/rcs-subtask2/releases/tag/english-3class-full-v1), not in Git). See [`output/english/three_class/final_full_data/README.md`](output/english/three_class/final_full_data/README.md). The API uses the three-class TF-IDF baseline for English.
- **Full results and error analysis:** [`output/english/three_class/README.md`](output/english/three_class/README.md).
- **Earlier binary runs** (two labels: `no` vs hate): their notebooks and the binary DeBERTa model are kept; their result files were removed on 2026-12-09 and remain in Git history.

| What | Where |
|---|---|
| Binary DeBERTa-v3 model from the earlier binary runs: config, tokenizer, label mapping, README (loading verified; the 738 MB weight file is in the GitHub Release [`english-deberta-v3-v1`](https://github.com/siddd26/rcs-subtask2/releases/tag/english-deberta-v3-v1)) | `models/english/deberta_v3_base_binary/` |
| Notebooks, binary (one per model + comparison) | `notebooks/english_hf_0*.ipynb` |
| Notebooks, three-class (one per model + comparison) | `notebooks/english_hf_3class_*.ipynb` |
| Three-class results, comparison, error analysis and report | `output/english/three_class/` |
| Quick guide for group members | [`README_COLLABORATORS.md`](README_COLLABORATORS.md) |

## Repository layout

```text
StereoQueerEval_training/   Supplied language datasets
data/english/               English Subtask 2 dataset extract and fixed split (used by the HF notebooks)
notebooks/ENG/              English EDA, preprocessing, and modeling notebooks
notebooks/english_hf_0*     English Hugging Face notebooks, binary (one per model + comparison)
notebooks/english_hf_3class_*  English Hugging Face notebooks, three-class official labels
notebooks/Dutch/            Dutch Task B analysis, preprocessing and experiments
models/english/             English model_ENG.joblib and model_ENG.pkl artifacts (binary), model_ENG_3class.joblib (three-class)
models/english/deberta_v3_base_binary/  Selected English HF model (config, tokenizer, labels; weights in GitHub Release english-deberta-v3-v1)
models/dutch/bertje_subtask_B_best/  Dutch BERTje checkpoint and tokenizer
output/english/metrics, predictions/  Re-check of the group's binary English baselines (verify_baseline_split.py)
output/english/three_class/ English HF three-class results, comparison and report
model_manager.py            Language detection and model routing
app.py                      FastAPI prediction endpoint
tests/                      Model-manager and API tests
requirements.txt            Python dependencies
```

Run the test suite from the repository root and append its output to `tests/test_log.txt`:

```powershell
"=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') ===" | Tee-Object -FilePath tests\test_log.txt -Append
python -m unittest discover -s tests -v 2>&1 | Tee-Object -FilePath tests\test_log.txt -Append
```

## Data, citation, and project notes

The `StereoQueerEval_training/` directory contains the supplied TSV datasets: English, Dutch, and Italian training files, plus a Farsi development file. The Dutch work includes copied original/cleaned data and fixed train, validation, and test splits under `notebooks/Dutch/data/`; its saved test metrics and reports are under `notebooks/Dutch/results/`. The English workflow is split into EDA, preprocessing, and baseline-modeling notebooks; it uses `yt_comment` as input text and `hate_speech` as the label. Run `02_TaskB_Preprocessing.ipynb` before `03_TaskB_Baseline_Modeling.ipynb`; prepared splits are written to the ignored `outputs/` directory. Check the dataset's terms and the task organizers' citation requirements before redistributing data or publishing results. Add a project license and formal citation once the team has confirmed the applicable terms.

This README follows the practical documentation principles in the [UC Berkeley Library guide to writing good documentation](https://guides.lib.berkeley.edu/how-to-write-good-documentation): project overview, installation, a runnable example, API behavior, reproducibility, and contributor information.
