# English DeBERTa-v3-base hate-speech model (binary)

The selected English Hugging Face model from Manthan's experiments (report `output/english/EXPERIMENT_REPORT.md` (the binary result files were removed from the repository on 2026-12-09; they remain in Git history before that date)).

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

This folder holds the files the training notebook saved, copied unchanged from the Kaggle output (`checkpoints/deberta_v3_seed42/best_model/` of Manthan's notebook `en-02-deberta-v3`):

| File | In Git? |
|---|---|
| `config.json` (architecture, `id2label`) | yes |
| `label_mapping.json`: `{"label2id": {"not_hate": 0, "hate": 1}, "id2label": {"0": "not_hate", "1": "hate"}}` | yes |
| `preprocessing_config.json` (input column, max length 256, truncation, label note) | yes |
| tokenizer: `spm.model`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json` | yes |
| **`model.safetensors`** (weights, 737.7 MB) | **no**: download from the GitHub Release (below) |
| `training_args.bin` (training settings; not needed for inference) | no |

**Getting the weights.** `model.safetensors` is attached to the repository's GitHub Release [`english-deberta-v3-v1`](https://github.com/siddd26/rcs-subtask2/releases/tag/english-deberta-v3-v1). It is too large for ordinary Git storage, and Git LFS's free 1 GB quota (already used by the 436 MB Dutch model) can't take it. Release files don't count towards that quota. This folder's `.gitignore` keeps the file out of commits. From the repository root in PowerShell:

```powershell
Invoke-WebRequest -Uri "https://github.com/siddd26/rcs-subtask2/releases/download/english-deberta-v3-v1/model.safetensors" -OutFile "models\english\deberta_v3_base_binary\model.safetensors"
(Get-FileHash "models\english\deberta_v3_base_binary\model.safetensors" -Algorithm SHA256).Hash
```

The hash must be `E81B163D04BC02C24FD29FC083BC56F97BB38FDD55ADA597AAA0E22D55CE75B7` (737,719,272 bytes). The release copy was downloaded and checked against the original on 2026-12-09. You can also download the file from the release page in a browser and put it in this folder; nothing else is needed.

**Verified (2026-12-09).** With all files in this folder, the model loaded with `transformers` 4.57.6 / `torch` 2.8.0 (CPU) and predicted all 598 test comments. It gave the same label as the saved Kaggle predictions (`output/english/deberta_v3/predictions/deberta_v3_seed42_test_predictions.tsv`) for **598 of 598**; the largest hate-probability difference was 0.0035 (fp32 on CPU vs fp16 on GPU). Macro-F1 0.7367, accuracy 0.7391, as reported. The `model_manager` example below was also run. When loading, the tokenizer prints a warning about an "incorrect regex pattern" / `fix_mistral_regex`; the identical predictions show it does not affect this model.

## Loading

Once `model.safetensors` is in this folder (requires `transformers`, `torch`, `sentencepiece`; the notebooks used `transformers==4.57.6`):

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

This model is not in the API. Since 2026-12-09 the API's `MODEL_REGISTRY` uses the three-class TF-IDF baseline (`models/english/model_ENG_3class.joblib`) for English, replacing the binary TF-IDF baseline (`models/english/model_ENG.joblib`).

The model is already trained, so you don't need to retrain it to use it.
