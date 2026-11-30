# Multilingual Hate-Speech Detection

This project develops and integrates language-specific models for hate-speech detection on the StereoQueerEval data, as part of SemEval 2027 Task 8, Subtask 2. A FastAPI endpoint routes each comment to its language model. English is currently integrated; Dutch, Italian, and Farsi models are still pending.

## Languages and evaluation

The table reports each team's held-out **test macro-F1**. Add the model name and score after evaluating each language. Do not enter a score until the corresponding trained model has been evaluated.

| Language | Code | Model name | Test macro-F1 |
|---|---|---|---:|
| English | EN | Logistic Regression (word + character TF-IDF) | 0.7320 |
| Dutch | NL | To be added |  |
| Italian | IT | To be added |  |
| Farsi (Persian) | FA | To be added |  |

English's binary model maps `no` to **Not Hate Speech** and `yes_implicit` / `yes_explicit` to **Hate Speech**. For reproducible comparisons, record the test split and evaluation method alongside new scores; do not compare scores calculated with different metrics.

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

Send a `POST` request to `/predict` with comment text. The language is detected automatically when `language` is omitted:

```json
{
  "text": "Everyone deserves equal rights and respect."
}
```

For short text or when you already know the language, provide its code:

```json
{
  "text": "Short text",
  "language": "EN"
}
```

The response has the same fields for each model:

```json
{
  "language": "EN",
  "model": "English Hate Speech Model",
  "prediction": "Not Hate Speech",
  "confidence": 0.83
}
```

Supported codes are `EN`, `NL`, `IT`, and `FA`. Automatic detection may ask for a language code if text is too short, ambiguous, or mixed. A model that is not integrated or whose files are missing returns HTTP `503`; invalid or uncertain input returns HTTP `422`. Currently only English requests can be predicted.

## How it works

1. `app.py` validates the request and exposes the `/predict` endpoint.
2. `model_manager.py` detects or accepts the language, loads that language's model on first use, then caches it.
3. The selected model applies its configured preprocessing and returns a label, model name, language code, and confidence when available.

The English pipeline uses the English cleaning rules from the notebook and its fitted word/character TF-IDF features with Logistic Regression. Do not apply English cleaning to other languages; configure each model with the preprocessing used during its training.

## Add a language model

Before adding a language to `MODEL_REGISTRY` in `model_manager.py`, obtain these details from the model's author:

- The trained model/checkpoint and any separate tokenizer or vectorizer files.
- The model architecture or factory function if the checkpoint contains only a PyTorch state dictionary.
- The original text cleaning, tokenization, and other preprocessing.
- The verified class-ID-to-label mapping.
- The test macro-F1, test split, and model name for the table above.

The manager has handlers for sklearn pipelines, separate sklearn classifiers and vectorizers, Hugging Face sequence classifiers, TorchScript models, and custom PyTorch state dictionaries. Install extra PyTorch/Transformers dependencies only if a contributed model requires them. Do not add placeholder models or report predictions before loading and testing the real artifact.

Only load `.pkl` and `.joblib` files from trusted sources because deserializing them can execute code.

## Repository layout

```text
StereoQueerEval_training/   Supplied language datasets
notebooks/ENG/              English analysis and model experiments
models/                     Saved English models
model_manager.py            Language detection and model routing
app.py                      FastAPI prediction endpoint
tests/                      Model-manager and API tests
requirements.txt            Python dependencies
```

Run the test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

## Data, citation, and project notes

The `StereoQueerEval_training/` directory contains the supplied TSV datasets: English, Dutch, and Italian training files, plus a Farsi development file. The English notebook uses `yt_comment` as input text and `hate_speech` as the label; it documents cleaning, analysis, model selection, and held-out evaluation. Check the dataset's terms and the task organizers' citation requirements before redistributing data or publishing results. Add a project license and formal citation once the team has confirmed the applicable terms.

This README follows the practical documentation principles in the [UC Berkeley Library guide to writing good documentation](https://guides.lib.berkeley.edu/how-to-write-good-documentation): project overview, installation, a runnable example, API behavior, reproducibility, and contributor information.
