# English DeBERTa-v3-base hate-speech model (binary)

The selected English Hugging Face model from Manthan's experiments (see `output/english/EXPERIMENT_REPORT.md`).

| | |
|---|---|
| Base model | `microsoft/deberta-v3-base` (Hugging Face) |
| Run | `deberta_v3_seed42`: the primary seed, best epoch 4 of 5 |
| Task | StereoQueerEval Subtask B (called Subtask 2 in this repository), English, **binary setup** |
| Labels | `0 = not_hate` (original label `no`); `1 = hate` (original labels `yes_implicit` or `yes_explicit`) |
| Input | raw `yt_comment` text, no cleaning; tokenizer max length 256, truncation on |
| Validation macro-F1 (binary) | **0.7466**, the highest of the four models' primary runs (selection rule) |
| Test macro-F1 (binary) | **0.7367** (accuracy 0.7391), 598 test comments, same split as the English baselines |

**Not three-class.** The model outputs two labels, not the official three (`no`, `yes_implicit`, `yes_explicit`). Its scores are binary macro-F1 and cannot be compared with official three-class Subtask B scores, such as the Dutch BERTje 0.5331.

**Why this model.** The model was chosen by validation macro-F1 of each model's primary run (seed 42), the rule fixed before testing. Twitter RoBERTa has a higher test score (0.7688), but choosing by test score would use the test set for selection. No transformer is significantly better than the TF-IDF baseline (0.7320) on this test set. Full comparison: `output/english/comparison/metrics/comparison_test.md`.

## Files

The trained weights are **not stored in Git**. They are in the output of Manthan's Kaggle notebook `en-02-deberta-v3` (private to his Kaggle account), at `checkpoints/deberta_v3_seed42/best_model/`. That folder holds what the training notebook saved:

- `config.json`, `model.safetensors` (weights; roughly 0.7 GB, estimated from the model size)
- tokenizer files written by `save_pretrained` (`tokenizer_config.json`, `special_tokens_map.json`, `spm.model` and related files)
- `label_mapping.json`: `{"label2id": {"not_hate": 0, "hate": 1}, "id2label": {"0": "not_hate", "1": "hate"}}`
- `preprocessing_config.json`: input column, max length 256, truncation, label note

To get the model, ask Manthan to download that folder from the Kaggle notebook's **Output** tab, or to share the notebook with you. Place the files directly in this folder (`models/english/deberta_v3_base_binary/`). Talk to the group before committing `model.safetensors`: `.gitattributes` sends `*.safetensors` to Git LFS, which already holds the 436 MB Dutch model, and GitHub's free LFS quota is 1 GB.

## Loading

After the files are in this folder (requires `transformers`, `torch`, `sentencepiece`; the notebooks used `transformers==4.57.6`):

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = "models/english/deberta_v3_base_binary"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()

text = "example comment"
inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
with torch.no_grad():
    probs = model(**inputs).logits.softmax(-1)[0]
label = model.config.id2label[int(probs.argmax())]   # "not_hate" or "hate"
print(label, float(probs[1]))                        # probs[1] = hate score
```

With the group's loader, `model_manager.HateSpeechModelManager` and its `hf_bert` handler, use a registry entry like the one the training notebook used to check this model. That check matched the notebook's labels on 50 of 50 test comments.

```python
from model_manager import HateSpeechModelManager

registry = {"EN": {"name": "English DeBERTa-v3-base (binary)", "type": "hf_bert",
                   "path": "models/english/deberta_v3_base_binary",
                   "tokenizer_path": "models/english/deberta_v3_base_binary",
                   "preprocessor": None, "labels": {0: "not_hate", 1: "hate"},
                   "hate_class_ids": [1], "max_length": 256,
                   "truncation": True, "padding": True}}
manager = HateSpeechModelManager(registry=registry)
print(manager.predict("example comment", language="EN"))
```

The API's `MODEL_REGISTRY` still uses the TF-IDF baseline (`models/english/model_ENG.joblib`) for English; it has not been changed.

The model is already trained, so you don't need to retrain it to use it. Loading from this folder has not yet been tested in this repository, because the weights are not here.
