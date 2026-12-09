# English Hugging Face models: guide for group members

A short guide to Manthan's English Hugging Face work: what it is, where it lives and how to use it.

## English model overview

- **What it does.** It fine-tunes four Hugging Face models to detect hate speech in English YouTube comments (StereoQueerEval Subtask 2 / B): Twitter RoBERTa (hate), DeBERTa-v3-base, HateBERT and mDeBERTa-v3-base, three seeds each. It compares them with the group's English TF-IDF baseline on the same data split.
- **Labels: binary, not the official three.** To match the English baseline, the labels are `0 = not_hate` (`no`) and `1 = hate` (`yes_implicit` or `yes_explicit`). The official Subtask 2 labels are `no`, `yes_implicit` and `yes_explicit`. These models cannot output that distinction, and their binary scores are not comparable with three-class scores.
- **Selected model: DeBERTa-v3-base (`microsoft/deberta-v3-base`), seed 42.** It was chosen by validation macro-F1, **0.7466**; its test macro-F1 is **0.7367** (accuracy 0.7391) on 598 comments. The TF-IDF baseline scores 0.7320 on the same test set. No transformer was significantly better than the baseline; see `output/english/EXPERIMENT_REPORT.md`.
- **Already trained.** You do not need to retrain anything to use the model or the results.

## Directory guide

| Folder | Contents |
|---|---|
| `models/english/deberta_v3_base_binary/` | Selected model: config, tokenizer, label mapping, README with loading code. Download the weight file from the GitHub Release (see below) |
| `models/english/model_ENG.joblib` | The group's TF-IDF baseline used by the API (unchanged) |
| `notebooks/english_hf_01_…04_*.ipynb` | Training and evaluation notebook per model (GPU) |
| `notebooks/english_hf_05_comparison_error_analysis.ipynb` | Comparison with the baselines, significance tests, error analysis (CPU) |
| `notebooks/english_hf_build_notebooks.py` | Generates the five notebooks; edit this, not the notebooks |
| `output/english/` | Metrics, classification reports, confusion matrices, plots, epoch logs, predictions, comparison, report; index in `output/english/README.md` |
| `data/english/` | English dataset extract and the fixed train/validation/test split |

## Getting the model weights

After a `git pull`, `models/english/deberta_v3_base_binary/` already has the config, tokenizer and label files. Only the weight file, **`model.safetensors` (737.7 MB), is not in Git**: it is too large for Git (and the Git LFS quota). It is attached to the GitHub Release [`english-deberta-v3-v1`](https://github.com/siddd26/rcs-subtask2/releases/tag/english-deberta-v3-v1). Download it into the folder from the repository root:

```powershell
Invoke-WebRequest -Uri "https://github.com/siddd26/rcs-subtask2/releases/download/english-deberta-v3-v1/model.safetensors" -OutFile "models\english\deberta_v3_base_binary\model.safetensors"
```

The folder's `.gitignore` keeps it out of commits. To check the download, see the SHA-256 in `models/english/deberta_v3_base_binary/README.md`.

With the weight file in place, loading was verified on 2026-12-09: the model reproduced the saved test predictions for 598 of 598 comments (macro-F1 0.7367).

## How to use the trained model

Install the dependencies:

```powershell
python -m pip install -r requirements.txt   # includes torch and transformers==4.57.6
python -m pip install sentencepiece          # needed by the DeBERTa tokenizer
```

Then, once the weights are in the folder:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = "models/english/deberta_v3_base_binary"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()

inputs = tokenizer("example comment", truncation=True, max_length=256, return_tensors="pt")
with torch.no_grad():
    probs = model(**inputs).logits.softmax(-1)[0]
print(model.config.id2label[int(probs.argmax())], float(probs[1]))  # "not_hate"/"hate", hate score
```

Pass the raw comment text; the model was trained without any cleaning. To use the group's `model_manager.HateSpeechModelManager` instead, see the registry example in `models/english/deberta_v3_base_binary/README.md`.

## How to reproduce the experiments

1. **GPU needed.** Use Google Colab (T4 or better) or Kaggle (GPU T4, Internet on). Each model takes a few minutes per seed on a T4. The comparison notebook runs on CPU.
2. **Open a notebook.** In Colab: `File → Open notebook → GitHub`, repository `siddd26/rcs-subtask2`, file `notebooks/english_hf_02_deberta_v3.ipynb` (or another). In Kaggle: `File → Import Notebook`.
3. **Run all.** The notebook installs `transformers==4.57.6`, `accelerate`, `sentencepiece` and `protobuf`, and clones this repository (branch `main`, set by `REPO_BRANCH` in the first code cell). It reads the data from `data/english/english_subtask2.tsv` and the split from `data/english/english_split_assignments.tsv`; you don't need to move any data.
4. **Results.** Each notebook writes to `output/english/<model>/` (on Colab: Google Drive `MyDrive/rcs_english_transformers/output/english/`; on Kaggle: the version's Output tab) and zips them as `<model>_results.zip`. Run `english_hf_05_comparison_error_analysis.ipynb` last.

Details, including Kaggle queue problems and resuming interrupted runs: `output/english/EXPERIMENT_REPORT.md` §5.

## Important notes for collaborators

- Do not modify the original dataset (`StereoQueerEval_training/`, `data/english/`).
- Do not overwrite the trained model or the results in `output/english/`; save new runs under a new name.
- Do not modify the existing baselines (`notebooks/ENG/`, `models/english/model_ENG.*`).
- Keep new experiments in separate notebooks or files.
- Record results the same way: same split, validation for model choice, test used once, and macro-F1 with the label setup stated.
- Follow the official Subtask 2 label definitions (`no`, `yes_implicit`, `yes_explicit`). Say clearly whether a result is binary or three-class.
