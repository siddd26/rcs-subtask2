# SemEval 2027 Task 8 — Subtask 2: Hate Speech

This repository contains our subgroup's work on hate-speech detection for the StereoQueerEval dataset.

## Repository layout

- `StereoQueerEval_training/` — source TSV files supplied for the task.
- `notebooks/ENG/` — English hate-speech notebook. Add other language notebooks in matching folders, such as `notebooks/IT/` and `notebooks/NL/`.
- `models/best_hate_speech_model.pkl` — fitted word + character TF-IDF Logistic Regression pipeline with the best held-out macro-F1 among the models tested so far.
- `models/english/english_model.joblib` — byte-for-byte copy of the existing English Logistic Regression pipeline for the unified manager.
- `model_manager.py` — language detection, model routing, and prediction API.
- `app.py` — minimal FastAPI prediction endpoint.
- `tests/test_model_manager.py` — tests for language routing, the available English model, and missing-model errors.
- `tests/test_api.py` — tests for API responses, validation, and error status codes.

The notebooks use the original task labels: `no`, `yes_implicit`, and `yes_explicit`. Any binary experiments should document how those labels are mapped.

## Unified model manager and API

The English pipeline is integrated and preserves the notebook's English cleaning and word/character TF-IDF pipeline. Dutch (`NL`), Italian (`IT`), and Farsi (`FA`) are recognized by language detection but cannot produce predictions until their team's trained model artifacts and integration metadata are added. No placeholder model is used.

The repository virtual environment is `env/`. To recreate it and install the dependencies on Windows:

```powershell
py -3.9 -m venv env
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Start the API from the repository root:

```powershell
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API. `POST /predict` accepts JSON such as:

```json
{"text": "A sufficiently long English comment to detect."}
```

To skip language detection, include a language code:

```json
{"text": "Short text", "language": "EN"}
```

A successful request returns the same fields for each model:

```json
{
  "language": "EN",
  "model": "English Hate Speech Model",
  "prediction": "Not Hate Speech",
  "confidence": 0.83
}
```

If a model is not configured or its file is missing, the API returns HTTP `503` with a `detail` message explaining the issue. Short or uncertain automatic detection, blank text, and unsupported language codes return HTTP `422`. Dutch, Italian, and Farsi models are not integrated yet.

Use the manager from Python:

```python
from model_manager import HateSpeechModelManager

manager = HateSpeechModelManager()
result = manager.predict("A sufficiently long English comment to detect.")
# Or supply a code explicitly, e.g. manager.predict("Short text", language="EN")
```

Automatic detection rejects short or ambiguous text and separately checks confidently detected sentence languages for mixed supported-language input; supply `EN`, `NL`, `IT`, or `FA` explicitly in those cases. Results always contain `language`, `model`, `prediction`, and `confidence`; confidence is `None` when the selected estimator has no probability API.

The manager supports sklearn pipelines or separate classifier/vectorizer files, Hugging Face sequence classifiers with their tokenizer, TorchScript models with a tokenizer, and custom PyTorch state dictionaries with a configured model factory. Add the language entry to `MODEL_REGISTRY` in `model_manager.py` only after verifying the original preprocessing, required model/tokenizer files, architecture, and class-to-label mapping:

- sklearn pipeline: `type="sklearn_pipeline"` and `path`; the saved pipeline should contain its fitted vectorizer and estimator.
- Separate sklearn files: `type="sklearn_separate"`, `model_path`, and `vectorizer_path`.
- Hugging Face: `type="hf_bert"` and the local model directory in `path`; optionally set `tokenizer_path`, `max_length`, and the verified `labels`.
- TorchScript: `type="torchscript"`, model `path`, and `tokenizer_path`.
- Custom PyTorch: `type="custom_pytorch"`, `weights_path`, and `model_factory="python.module:build_model"`. Supply the original tokenizer via `tokenizer_path` or a `tokenizer_factory`; the factory must return an adapter callable compatible with the model's input format.

Set `labels` to the actual model class-ID mapping and `preprocessor` to the original language-specific preprocessing function when preprocessing is not included in the saved pipeline/tokenizer. PyTorch/Transformers are optional and must be installed separately when needed. For a state dictionary, the teammate must provide the Python module and factory that recreates the trained architecture.

Only load `.pkl`/`.joblib` files from trusted sources; deserialization can execute code.

## Current progress

The English word + character Logistic Regression model is integrated (held-out test macro-F1: **0.7320**), with API and model-manager tests covering the available model and missing-model responses. Dutch, Italian, and Farsi models remain pending; their trained files and verified preprocessing/label mappings are needed before those languages can produce predictions.