"""Generate the English transformer notebooks from one source.

    python notebooks/english_transformers/build_notebooks.py

Writes, next to this file:
    01_twitter_roberta.ipynb, 02_deberta_v3.ipynb, 03_hatebert.ipynb, 04_mdeberta_v3.ipynb
        one GPU notebook per model; outputs only to results/english_transformers/<model_key>/
    05_comparison_error_analysis.ipynb
        CPU notebook; reads the per-model outputs and the reproduced baselines;
        writes results/english_transformers/comparison/

Shared code is defined once here and copied into each notebook, so every notebook runs on its
own in Colab or Kaggle. Edit this file, not the notebooks, and re-run it. Requires nbformat.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).absolute().parent

MODELS = {
    "twitter_roberta": {
        "number": "01", "hf_id": "cardiffnlp/twitter-roberta-base-hate-latest",
        "display": "Twitter RoBERTa (twitter-roberta-base-hate-latest)",
        "smoke_id": "hf-internal-testing/tiny-random-RobertaForSequenceClassification",
        "card": """**Model card** (checked 2026-12-07): `cardiffnlp/twitter-roberta-base-hate-latest` is `twitter-roberta-base-2022-154m` fine-tuned for **binary** hate-speech detection on 13 English hate-speech datasets (licence CC-BY-4.0). Head: `0 = NOT-HATE`, `1 = HATE`. Tokenizer: RoBERTa BPE (cased), 512-token limit. No preprocessing guidance.

Generic hate labels differ from the StereoQueerEval annotation (which also counts implicit hate and stereotypes about LGBTQIA+ people), so the model is **fine-tuned** on our training split. Its output order matches ours, so the next cell checks the downloaded config and, if it matches, fine-tunes from the existing head. The pretrained head is also scored **without fine-tuning** as a reference (no tuning, so scoring it on test does not leak).""",
    },
    "deberta_v3": {
        "number": "02", "hf_id": "microsoft/deberta-v3-base", "display": "DeBERTa-v3-base",
        "smoke_id": "hf-internal-testing/tiny-random-DebertaV2ForSequenceClassification",
        "card": """**Model card** (checked 2026-12-07): `microsoft/deberta-v3-base` (model type `deberta-v2`, 12 layers, hidden size 768, 128K-token SentencePiece vocabulary, cased, licence MIT) is a general English encoder with **no classification head**; a new 2-class head is added (the "newly initialized" warning is expected).""",
    },
    "hatebert": {
        "number": "03", "hf_id": "GroNLP/hateBERT", "display": "HateBERT",
        "smoke_id": "hf-internal-testing/tiny-random-BertForSequenceClassification",
        "card": """**Model card** (checked 2026-12-08): `GroNLP/hateBERT` is English BERT-base **uncased** (WordPiece, 30,522 tokens, 512 positions), further pre-trained with masked language modelling on RAL-E — over one million Reddit posts from communities banned for being offensive, abusive or hateful (licence Apache-2.0). The checkpoint is a masked-LM model with **no classification head**; a new 2-class head is added. The tokenizer lowercases internally (`do_lower_case: true`); the raw comment is passed as for the other models.""",
    },
    "mdeberta_v3": {
        "number": "04", "hf_id": "microsoft/mdeberta-v3-base", "display": "mDeBERTa-v3-base",
        "smoke_id": "hf-internal-testing/tiny-random-DebertaV2ForSequenceClassification",
        "card": """**Model card** (checked 2026-12-08): `microsoft/mdeberta-v3-base` is the **multilingual** DeBERTa-v3 (model type `deberta-v2`, 12 layers, hidden size 768, cased SentencePiece vocabulary of 250K tokens, trained on CC100 in many languages, licence MIT). About 86M backbone parameters plus 190M in the embedding layer. **No classification head**; a new 2-class head is added. It is included because the shared task is multilingual; here it is trained and tested on English only.

DeBERTa-family models can produce non-finite losses under fp16. If that happens, `run_experiment` retrains that seed in fp32 automatically and records it in the run summary.""",
    },
}
ORDER = list(MODELS)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


def fill(text, **values):
    for key, value in values.items():
        text = text.replace(f"__{key}__", value)
    return text


# ----------------------------------------------------------------------------- shared cells
SETUP_MD = r"""
## 2. Environment, installation and storage

The notebook detects where it runs:

| | Colab | Kaggle | Other (local) |
|---|---|---|---|
| Outputs | Google Drive, `DRIVE_ROOT` | `/kaggle/working` | repository `results/`, checkpoints in ignored `outputs/` |
| Repository files | cloned from GitHub | cloned from GitHub, or a Kaggle dataset | the checkout it runs in |

Repository files reused: `data/english/` (dataset and the baselines' split), `model_manager.py` (the group's model loader), `notebooks/Dutch/results/bertje_subtask_B/experiment_config.json` (BERTje settings, used as base hyperparameters) and `results/english_transformers/{metrics,predictions}/` (reproduced baseline scores and predictions).

**If cloning fails** (private repository, or Kaggle internet off): on Colab upload those files to `DRIVE_ROOT/repo_inputs/` with the same paths; on Kaggle upload them as a private dataset with the same layout and add it with `Add Input`.

**One GPU only.** Training is pinned to the first GPU (`CUDA_VISIBLE_DEVICES=0`); on Kaggle's "T4 x2" the Trainer would otherwise split each batch over two GPUs and double the effective batch size.

**Resuming on Kaggle.** `/kaggle/working` is not kept between sessions. Add the previous version's output as input (`Add Input → Your Work`); finished runs found under `/kaggle/input/` are copied and skipped.

`SMOKE_TEST` is **only** a code check (tiny random models, a few rows, CPU). Its outputs are labelled `SMOKE_TEST_NOT_RESULTS` and are meaningless. Never use it to get past the GPU check.
"""

SETUP_CODE = r"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

NOTEBOOK_KIND = "__KIND__"          # a model key, or "comparison"
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
KAGGLE_WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
KAGGLE_INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"  # code check only; keep False for real runs
USE_DRIVE = IN_COLAB and not SMOKE_TEST
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")     # one GPU everywhere; set before importing torch
REPO_URL = "https://github.com/siddd26/rcs-subtask2.git"
REPO_BRANCH = "Manthan"
DRIVE_ROOT = Path("/content/drive/MyDrive/rcs_english_transformers")
FORCE_RERUN = False  # True retrains runs that already finished

if (IN_COLAB or IN_KAGGLE) and NOTEBOOK_KIND != "comparison":
    # Pinned to the version in requirements.txt; the platform's preinstalled torch is used.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==4.57.6", "accelerate>=1.0", "sentencepiece", "protobuf"], check=True)
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
print(f"Notebook: {NOTEBOOK_KIND} | Colab: {IN_COLAB} | Kaggle: {IN_KAGGLE} | smoke test: {SMOKE_TEST}")
if SMOKE_TEST:
    print("\n*** SMOKE_TEST is ON: tiny random models, few rows. Outputs are NOT results. ***\n")

def find_repo_root(start):
    for path in (start, *start.parents):
        if (path / "data" / "english" / "english_subtask2.tsv").exists():
            return path
    return None

INPUT_ROOT = find_repo_root(Path.cwd())
if INPUT_ROOT is None and USE_DRIVE and (DRIVE_ROOT / "repo_inputs" / "data" / "english").exists():
    INPUT_ROOT = DRIVE_ROOT / "repo_inputs"
if INPUT_ROOT is None and IN_KAGGLE and KAGGLE_INPUT.exists():
    for marker in sorted(KAGGLE_INPUT.glob("**/data/english/english_subtask2.tsv")):
        INPUT_ROOT = marker.parents[2]
        break
if INPUT_ROOT is None and (IN_COLAB or IN_KAGGLE):
    # Outside /kaggle/working so the repository is not saved as notebook output; Git LFS files skipped.
    clone_dir = Path("/tmp/rcs-subtask2") if IN_KAGGLE else Path("/content/rcs-subtask2")
    if not clone_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(clone_dir)],
                       check=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    INPUT_ROOT = find_repo_root(clone_dir)
if INPUT_ROOT is None:
    raise FileNotFoundError("Repository files not found; see section 2.")

DATA_DIR = INPUT_ROOT / "data" / "english"
sys.path.insert(0, str(INPUT_ROOT))
import model_manager                                    # the group's model loader, reused
from model_manager import HateSpeechModelManager
BERTJE_CONFIG_PATH = INPUT_ROOT / "notebooks" / "Dutch" / "results" / "bertje_subtask_B" / "experiment_config.json"
BASELINE_METRICS = INPUT_ROOT / "results" / "english_transformers" / "metrics" / "baselines_reproduced.json"
BASELINE_PREDICTIONS = INPUT_ROOT / "results" / "english_transformers" / "predictions"

if SMOKE_TEST:
    import tempfile
    # SMOKE_WORK_ROOT lets the smoke runs of all five notebooks share one temporary folder.
    WORK_ROOT = Path(os.environ.get("SMOKE_WORK_ROOT") or tempfile.mkdtemp(prefix="smoke_en_transformers_"))
    RESULTS_ROOT, CHECKPOINT_DIR = WORK_ROOT / "results" / "english_transformers", WORK_ROOT / "checkpoints"
elif USE_DRIVE:
    RESULTS_ROOT, CHECKPOINT_DIR = DRIVE_ROOT / "results" / "english_transformers", DRIVE_ROOT / "checkpoints"
elif IN_KAGGLE:
    RESULTS_ROOT, CHECKPOINT_DIR = KAGGLE_WORKING / "results" / "english_transformers", KAGGLE_WORKING / "checkpoints"
else:
    RESULTS_ROOT = INPUT_ROOT / "results" / "english_transformers"
    CHECKPOINT_DIR = INPUT_ROOT / "outputs" / "english_transformer_checkpoints"
RESULTS_DIR = RESULTS_ROOT / NOTEBOOK_KIND             # this notebook writes only here
for sub in ("metrics", "logs", "predictions", "figures", "error_analysis", "configs"):
    (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)
if NOTEBOOK_KIND != "comparison":
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def copy_finished_runs(source_dir, target_dir):
    # Copies every completed run (all files named <run>_*) from an earlier output folder.
    copied = []
    for summary in sorted(source_dir.glob("metrics/*_summary.json")):
        if json.loads(summary.read_text(encoding="utf-8")).get("status") != "completed":
            continue
        run = summary.name[: -len("_summary.json")]
        for f in source_dir.rglob(f"{run}_*"):
            target = target_dir / f.relative_to(source_dir)
            if f.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
        copied.append(run)
    return copied

if IN_KAGGLE and KAGGLE_INPUT.exists() and NOTEBOOK_KIND != "comparison":
    for old in sorted(KAGGLE_INPUT.glob(f"**/results/english_transformers/{NOTEBOOK_KIND}")):
        print("Copied finished runs from earlier output:", copy_finished_runs(old, RESULTS_DIR))
print("Inputs:     ", INPUT_ROOT)
print("Results:    ", RESULTS_DIR)
"""

DATA_MD = r"""
## 3. Dataset loading and validation

`english_subtask2.tsv` holds all 2,989 English rows with the original columns unchanged, plus `hate_speech_bin` and `split` (the English baselines' split, verified in `data/english/DATASET_SUMMARY.md`).

**Label setup.** The official Subtask B has three labels and is scored with three-class macro-F1. The existing English baselines merge the two hate labels, and the project uses the **same binary mapping** so the comparison is direct: `no` → 0 `not_hate`; `yes_implicit`, `yes_explicit` → 1 `hate`. Scores here are **binary macro-F1**, not official Subtask B scores.
"""

DATA_CODE = r"""
import numpy as np
import pandas as pd

data = pd.read_csv(DATA_DIR / "english_subtask2.tsv", sep="\t", dtype=str, keep_default_na=False)
assignments = pd.read_csv(DATA_DIR / "english_split_assignments.tsv", sep="\t", dtype=str)
data["hate_speech_bin"] = data["hate_speech_bin"].astype(int)

BINARY_MAP = {"no": 0, "yes_implicit": 1, "yes_explicit": 1}
LABEL_NAMES = ["not_hate", "hate"]
ID2LABEL = dict(enumerate(LABEL_NAMES))
LABEL2ID = {name: i for i, name in ID2LABEL.items()}
TEXT_COLUMN = "yt_comment"   # same input field as the baselines; raw text, no cleaning

assert len(data) == 2989, len(data)
assert data["StereoQueerEval_id"].is_unique
assert data["StereoQueerEval_id"].str.startswith("training_EN_").all(), "non-English IDs found"
assert set(data["hate_speech"]) == set(BINARY_MAP)
assert (data["hate_speech"].map(BINARY_MAP) == data["hate_speech_bin"]).all()
merged = data.merge(assignments, on="StereoQueerEval_id", suffixes=("", "_assigned"), validate="one_to_one")
assert (merged["split"] == merged["split_assigned"]).all()
assert data["split"].value_counts().to_dict() == {"train": 1793, "validation": 598, "test": 598}

def load_split(name):
    ids = (assignments[assignments["split"] == name]
           .assign(split_order=lambda d: d["split_order"].astype(int))
           .sort_values("split_order")["StereoQueerEval_id"])
    return data.set_index("StereoQueerEval_id").loc[ids].reset_index()

train_df, val_df, test_df = (load_split(s) for s in ("train", "validation", "test"))
if SMOKE_TEST:
    take = lambda df, n: df.groupby("hate_speech_bin", group_keys=False).head(n // 2)
    train_df, val_df, test_df = take(train_df, 64), take(val_df, 32), take(test_df, 32)
display(pd.crosstab(data["split"], data["hate_speech"], margins=True))
print(f"train {len(train_df)} | validation {len(val_df)} | test {len(test_df)}")
"""

ENV_CODE = r"""
import platform

import sklearn
import torch
import transformers

if torch.cuda.is_available():
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_MEMORY_GB = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
else:
    GPU_NAME, GPU_MEMORY_GB = "none (CPU)", 0.0
    if not SMOKE_TEST:
        raise RuntimeError(
            "No GPU found. Colab: Runtime → Change runtime type → T4 GPU. "
            "Kaggle: Settings → Accelerator → GPU T4 x2. Then run all again. "
            "Do not switch on SMOKE_TEST to get past this check: it does not train the real models.")
GPU_CAPABILITY = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
if GPU_CAPABILITY is not None and GPU_CAPABILITY < (7, 0):
    raise RuntimeError(f"{GPU_NAME} (compute capability {GPU_CAPABILITY}) is not supported by current "
                       "PyTorch builds. Choose a T4 GPU (Kaggle: GPU T4 x2).")
# bf16 only with native support (A100, L4: capability >= 8.0). A T4 (7.5) reports bf16 through slow
# emulation, so T4 uses fp16, as the Dutch BERTje run did.
USE_BF16 = GPU_CAPABILITY is not None and GPU_CAPABILITY >= (8, 0)
USE_FP16 = GPU_CAPABILITY is not None and not USE_BF16
ENVIRONMENT = {
    "python": platform.python_version(), "torch": torch.__version__,
    "transformers": transformers.__version__, "scikit_learn": sklearn.__version__,
    "pandas": pd.__version__, "gpu": GPU_NAME, "gpu_memory_gb": GPU_MEMORY_GB,
    "gpu_capability": GPU_CAPABILITY, "gpus_visible": torch.cuda.device_count(), "cuda": torch.version.cuda,
    "mixed_precision": "bf16" if USE_BF16 else "fp16" if USE_FP16 else "none",
    "colab": IN_COLAB, "kaggle": IN_KAGGLE, "smoke_test": SMOKE_TEST,
}
(RESULTS_DIR / "configs" / "environment.json").write_text(json.dumps(ENVIRONMENT, indent=2), encoding="utf-8")
print(json.dumps(ENVIRONMENT, indent=2))
"""

CONFIG_MD = r"""
## 5. Configuration and seeds

Hyperparameters start from the group's Dutch BERTje run (`notebooks/Dutch/results/bertje_subtask_B/experiment_config.json`: learning rate 2e-5, batch size 16, weight decay 0.01, seed 42, mixed precision, macro-F1 as main metric). English-specific changes are in `DEVIATIONS` and saved with every run. All four transformer notebooks use exactly this configuration.

Three seeds per model. Seed 42 (`PRIMARY_SEED`, the baselines' seed) is fixed in advance for predictions, figures and error analysis; seeds 43 and 44 measure run-to-run variation. To save GPU time, set `SEEDS = [42]` and add the others later — finished runs are skipped. GPU training is not bit-exact, so re-runs can differ slightly.
"""

CONFIG_CODE = r"""
from transformers import set_seed

SEEDS = [42, 43, 44]
PRIMARY_SEED = 42
bertje = json.loads(BERTJE_CONFIG_PATH.read_text(encoding="utf-8"))
TRAIN_CONFIG = {
    "max_length": bertje["max_length"], "learning_rate": bertje["learning_rate"],
    "train_batch_size": bertje["train_batch_size"], "eval_batch_size": bertje["eval_batch_size"],
    "num_epochs": bertje["epochs"], "weight_decay": bertje["weight_decay"],
    "main_metric": bertje["main_metric"], "warmup_ratio": 0.0, "lr_scheduler": "linear",
    "early_stopping_patience": None,
}
DEVIATIONS = {
    "max_length": (256, "training comments within 128 tokens: 95.3% (RoBERTa) / 95.6% (DeBERTa); "
                        "within 256: 99.3% / 99.4% (measured 2026-12-07; each notebook re-checks its tokenizer)"),
    "num_epochs": (5, "upper limit; early stopping on validation macro-F1 picks the epoch"),
    "early_stopping_patience": (2, "stop after 2 epochs without validation macro-F1 improvement"),
    "warmup_ratio": (0.1, "linear warm-up for the first 10% of steps"),
}
for name, (value, _) in DEVIATIONS.items():
    TRAIN_CONFIG[name] = value
TRAIN_CONFIG["base_config"] = str(BERTJE_CONFIG_PATH.relative_to(INPUT_ROOT)).replace("\\", "/")
TRAIN_CONFIG["deviations_from_base"] = {k: v[1] for k, v in DEVIATIONS.items()}
assert bertje["random_seed"] == PRIMARY_SEED
USE_CLASS_WEIGHTS = False   # training classes 47/53 (ratio 1.12): close to balanced

MODEL_KEY = NOTEBOOK_KIND
MODEL_SPECS = {MODEL_KEY: {"hf_id": "__HF_ID__", "display": "__DISPLAY__", "overrides": {}}}
if SMOKE_TEST:  # tiny random models and short runs: checks that the code runs, nothing else
    SEEDS = [42]
    TRAIN_CONFIG.update(max_length=64, num_epochs=2, train_batch_size=8, eval_batch_size=8)
    MODEL_SPECS[MODEL_KEY]["hf_id"] = "__SMOKE_ID__"
set_seed(PRIMARY_SEED)
print(json.dumps({"model": MODEL_SPECS[MODEL_KEY], **TRAIN_CONFIG}, indent=2))
"""

TOKEN_MD = r"""
## 6. Tokenization

The model's own tokenizer on the raw comment. Token-length coverage is measured on the **training** split only, to check `max_length`; longer comments are truncated from the end.
"""

TOKEN_CODE = r"""
from transformers import AutoTokenizer

class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings, self.labels = encodings, list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[i])
        return item

def encode(tokenizer, frame, max_length):
    enc = tokenizer(frame[TEXT_COLUMN].tolist(), truncation=True, max_length=max_length)
    return EncodedDataset(enc, frame["hate_speech_bin"])

TOKENIZERS = {MODEL_KEY: AutoTokenizer.from_pretrained(MODEL_SPECS[MODEL_KEY]["hf_id"])}
lengths = np.array([len(ids) for ids in TOKENIZERS[MODEL_KEY](train_df[TEXT_COLUMN].tolist())["input_ids"]])
token_report = {"model": MODEL_KEY, "tokenizer": type(TOKENIZERS[MODEL_KEY]).__name__,
                "median": float(np.median(lengths)), "p95": float(np.percentile(lengths, 95)),
                "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max()),
                **{f"share_within_{n}": round(float((lengths <= n).mean()), 4) for n in (128, 256, 512)}}
(RESULTS_DIR / "configs" / f"{MODEL_KEY}_token_lengths.json").write_text(json.dumps(token_report, indent=2), encoding="utf-8")
display(pd.DataFrame([token_report]))
"""

HELPERS_MD = r"""
## 7. Training and evaluation code (identical in every model notebook)

`run_experiment(model_key, seed)`:

1. Fine-tunes on **train**, evaluates on **validation** after every epoch and keeps the epoch with the best validation macro-F1 (early stopping after 2 epochs without improvement).
2. Saves epoch checkpoints to `CHECKPOINT_DIR/<run>/`; an interrupted run resumes from the latest one.
3. If a run under fp16 produces a non-finite loss, it is retrained in fp32 and this is recorded (`precision_used`, `warnings`).
4. Only after training ends, predicts the **test** split once with the selected model.
5. Writes metrics, logs, predictions, figures, misclassified examples and the configuration to this model's `RESULTS_DIR`, using the group's BERTje file formats, then deletes epoch checkpoints. The selected model is kept for `PRIMARY_SEED`, with `label_mapping.json` / `preprocessing_config.json` as in `models/dutch/bertje_subtask_B_best/`.
6. Loads the saved model through `model_manager.HateSpeechModelManager` and checks it gives the same predictions.

A run that already has `metrics/<run>_summary.json` is loaded instead of retrained, unless `FORCE_RERUN = True`.
"""

HELPERS_CODE = r"""
import time
import warnings

import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from transformers import (AutoConfig, AutoModelForSequenceClassification, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def classification_metrics(y_true, y_pred):
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "support": int(s[i])} for i, name in ID2LABEL.items()},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    m = classification_metrics(labels, np.argmax(logits, axis=-1))
    return {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}

def softmax(logits):
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)

def prediction_frame(frame, probs):
    pred = probs.argmax(axis=1)
    out = frame[["StereoQueerEval_id", "hate_speech", "hate_speech_bin", "stereotype", TEXT_COLUMN]].copy()
    out = out.rename(columns={"hate_speech_bin": "true_bin"})
    out["pred_bin"] = pred
    out["prob_hate"] = probs[:, 1].round(6)
    out["true_label"] = out["true_bin"].map(ID2LABEL)
    out["pred_label"] = out["pred_bin"].map(ID2LABEL)
    out["error_type"] = np.select([(out.true_bin == 0) & (pred == 1), (out.true_bin == 1) & (pred == 0)],
                                  ["false_positive", "false_negative"], "")
    return out

def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(np.array(cm)):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > np.max(cm) / 2 else "black")
    ax.set_xticks([0, 1], LABEL_NAMES); ax.set_yticks([0, 1], LABEL_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def epoch_table(log_history):
    train_loss = {round(e["epoch"]): e["loss"] for e in log_history if "loss" in e}
    rows = [{"epoch": round(e["epoch"]), "step": e.get("step"), "train_loss": train_loss.get(round(e["epoch"])),
             "val_loss": e["eval_loss"], "val_accuracy": e.get("eval_accuracy"),
             "val_macro_precision": e.get("eval_macro_precision"), "val_macro_recall": e.get("eval_macro_recall"),
             "val_macro_f1": e.get("eval_macro_f1")} for e in log_history if "eval_loss" in e]
    return pd.DataFrame(rows).drop_duplicates("epoch", keep="last")

def plot_curves(epochs, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(epochs.epoch, epochs.train_loss, marker="o", label="train loss")
    axes[0].plot(epochs.epoch, epochs.val_loss, marker="o", label="validation loss")
    axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].set_title("Loss")
    axes[1].plot(epochs.epoch, epochs.val_macro_f1, marker="o", color="C2")
    axes[1].set_xlabel("epoch"); axes[1].set_title("Validation macro-F1")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def save_outputs(run_name, display_name, val_probs, test_probs):
    val_pred, test_pred = prediction_frame(val_df, val_probs), prediction_frame(test_df, test_probs)
    val_pred.to_csv(RESULTS_DIR / "predictions" / f"{run_name}_validation_predictions.tsv", sep="\t", index=False)
    test_pred.to_csv(RESULTS_DIR / "predictions" / f"{run_name}_test_predictions.tsv", sep="\t", index=False)
    val_m = classification_metrics(val_pred.true_bin, val_pred.pred_bin)
    test_m = classification_metrics(test_pred.true_bin, test_pred.pred_bin)
    report = classification_report(test_pred.true_bin, test_pred.pred_bin, labels=[0, 1],
                                   target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    report_txt = classification_report(test_pred.true_bin, test_pred.pred_bin, labels=[0, 1],
                                       target_names=LABEL_NAMES, digits=4, zero_division=0)
    (RESULTS_DIR / "metrics" / f"{run_name}_test_classification_report.txt").write_text(report_txt, encoding="utf-8")
    write_json(RESULTS_DIR / "metrics" / f"{run_name}_test_classification_report.json", report)
    # Same file formats as notebooks/Dutch/results/bertje_subtask_B/.
    pd.DataFrame(report).T.to_csv(RESULTS_DIR / "metrics" / f"{run_name}_classification_report.csv")
    pd.DataFrame(test_m["confusion_matrix_rows_true_cols_pred"], index=[f"Actual_{n}" for n in LABEL_NAMES],
                 columns=[f"Predicted_{n}" for n in LABEL_NAMES]
                 ).to_csv(RESULTS_DIR / "metrics" / f"{run_name}_confusion_matrix.csv")
    write_json(RESULTS_DIR / "metrics" / f"{run_name}_test_metrics.json",
               {f"eval_{k}": test_m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")})
    plot_confusion(test_m["confusion_matrix_rows_true_cols_pred"], f"{display_name}\ntest",
                   RESULTS_DIR / "figures" / f"{run_name}_test_confusion_matrix.png")
    test_pred[test_pred.error_type != ""].to_csv(
        RESULTS_DIR / "error_analysis" / f"{run_name}_test_misclassified.tsv", sep="\t", index=False)
    print(f"{display_name}: validation macro-F1 {val_m['macro_f1']:.4f} | test macro-F1 {test_m['macro_f1']:.4f}")
    print(report_txt)
    return val_m, test_m

def load_model(model_key):
    spec = MODEL_SPECS[model_key]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["hf_id"], num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if not spec.get("reuse_pretrained_head", False) and hasattr(model, "classifier"):
        model.classifier.apply(model._init_weights)   # a head whose labels differ starts fresh
    return model, [str(w.message) for w in caught]

def check_with_model_manager(model_key, model_dir, test_probs, cfg, n=50):
    # Loads the saved model through the group's HateSpeechModelManager ("hf_bert" handler) with a
    # local registry (MODEL_REGISTRY untouched) and compares predictions on the first n test comments.
    registry = {"EN": {"name": MODEL_SPECS[model_key]["display"], "type": "hf_bert",
                       "path": str(model_dir), "tokenizer_path": str(model_dir), "preprocessor": None,
                       "labels": ID2LABEL, "hate_class_ids": [1], "max_length": cfg["max_length"],
                       "truncation": True, "padding": True}}
    manager = HateSpeechModelManager(registry=registry)
    results = [manager.predict(text, language="EN") for text in test_df[TEXT_COLUMN].head(n)]
    agree = [r["prediction"] == ID2LABEL[int(p.argmax())] for r, p in zip(results, test_probs[:n])]
    max_diff = max(abs(r["hate_score"] - float(p[1])) for r, p in zip(results, test_probs[:n]))
    check = {"comments_checked": len(results), "same_label": int(sum(agree)),
             "max_abs_difference_hate_score": round(max_diff, 5),
             "note": "notebook predictions may use fp16/bf16; model_manager runs fp32"}
    print("model_manager check:", check)
    return check

def train_once(model_key, seed, cfg, run_ckpt, fp16, bf16, resume):
    set_seed(seed)
    tokenizer = TOKENIZERS[model_key]
    datasets = {name: encode(tokenizer, frame, cfg["max_length"])
                for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df))}
    model, load_warnings = load_model(model_key)
    args = TrainingArguments(
        output_dir=str(run_ckpt), seed=seed, data_seed=seed,
        learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"], lr_scheduler_type=cfg["lr_scheduler"],
        per_device_train_batch_size=cfg["train_batch_size"], per_device_eval_batch_size=cfg["eval_batch_size"],
        num_train_epochs=cfg["num_epochs"], eval_strategy="epoch", save_strategy="epoch",
        logging_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, save_total_limit=2, fp16=fp16, bf16=bf16, report_to="none",
        dataloader_num_workers=2 if (IN_COLAB or IN_KAGGLE) else 0, use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=datasets["train"], eval_dataset=datasets["validation"],
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.train(resume_from_checkpoint=True if resume else None)
    return trainer, datasets, load_warnings + sorted({str(w.message) for w in caught})

def run_experiment(model_key, seed):
    spec = MODEL_SPECS[model_key]
    cfg = {**TRAIN_CONFIG, **spec["overrides"]}
    run_name = f"{model_key}_seed{seed}"
    summary_path = RESULTS_DIR / "metrics" / f"{run_name}_summary.json"
    if summary_path.exists() and not FORCE_RERUN:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") == "completed":
            print(f"{run_name}: already completed, loaded")
            return summary
    run_ckpt = CHECKPOINT_DIR / run_name
    if FORCE_RERUN and run_ckpt.exists():
        shutil.rmtree(run_ckpt)
    resume = any(run_ckpt.glob("checkpoint-*"))
    fp16, bf16 = USE_FP16, USE_BF16
    summary = {
        "run": run_name, "model_key": model_key, "model": spec["display"], "hf_id": spec["hf_id"],
        "seed": seed, "primary_seed": seed == PRIMARY_SEED, "status": "started",
        "label_setup": "binary: no->not_hate(0); yes_implicit, yes_explicit->hate(1)",
        "reuse_pretrained_head": bool(spec.get("reuse_pretrained_head", False)),
        "text_column": TEXT_COLUMN, "preprocessing": "none (raw yt_comment); model tokenizer only",
        "data": {"file": "data/english/english_subtask2.tsv", "rows": int(len(data)), "train": int(len(train_df)),
                 "validation": int(len(val_df)), "test": int(len(test_df)),
                 "split": "baseline split: stratified (binary) 60/20/20, random_state=42"},
        "hyperparameters": cfg, "class_weights": USE_CLASS_WEIGHTS, "environment": ENVIRONMENT,
        "resumed_from_checkpoint": resume, "warnings": [],
    }
    write_json(RESULTS_DIR / "configs" / f"{run_name}_config.json", summary)
    write_json(summary_path, summary)

    start = time.time()
    trainer, datasets, run_warnings = train_once(model_key, seed, cfg, run_ckpt, fp16, bf16, resume)
    epochs = epoch_table(trainer.state.log_history)
    finite = np.isfinite(epochs[["train_loss", "val_loss"]].astype(float).to_numpy()).all()
    if not finite and fp16:
        summary["warnings"].append("fp16 produced a non-finite loss; this seed was retrained in fp32")
        del trainer
        shutil.rmtree(run_ckpt, ignore_errors=True)
        fp16 = bf16 = False
        trainer, datasets, run_warnings = train_once(model_key, seed, cfg, run_ckpt, fp16, bf16, False)
        epochs = epoch_table(trainer.state.log_history)
        finite = np.isfinite(epochs[["train_loss", "val_loss"]].astype(float).to_numpy()).all()
    if not finite:
        summary["warnings"].append("non-finite loss in at least one epoch")
    summary["warnings"] += run_warnings
    summary["precision_used"] = "bf16" if bf16 else "fp16" if fp16 else "fp32"
    summary["training_seconds_this_session"] = round(time.time() - start, 1)

    # experiment_config.json in the same layout as the Dutch BERTje run.
    write_json(RESULTS_DIR / "configs" / f"{run_name}_experiment_config.json", {
        "model_name": spec["hf_id"], "task": "Subtask B - Hate Speech Detection (binary setup)",
        "language": "English", "num_labels": 2, "label_mapping": LABEL2ID, "max_length": cfg["max_length"],
        "epochs": cfg["num_epochs"], "train_batch_size": cfg["train_batch_size"],
        "eval_batch_size": cfg["eval_batch_size"], "learning_rate": cfg["learning_rate"],
        "weight_decay": cfg["weight_decay"], "random_seed": seed, "fp16": fp16, "bf16": bf16,
        "main_metric": cfg["main_metric"], "warmup_ratio": cfg["warmup_ratio"],
        "early_stopping_patience": cfg["early_stopping_patience"], "train_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)), "test_samples": int(len(test_df))})
    epochs.to_csv(RESULTS_DIR / "logs" / f"{run_name}_epochs.csv", index=False)
    write_json(RESULTS_DIR / "logs" / f"{run_name}_training_history.json", trainer.state.log_history)
    plot_curves(epochs, f"{spec['display']} (seed {seed})", RESULTS_DIR / "figures" / f"{run_name}_training_curves.png")
    best_row = epochs.loc[epochs.val_macro_f1.idxmax()]
    summary.update(epochs_trained=int(epochs.epoch.max()), best_epoch=int(best_row.epoch),
                   best_validation_macro_f1=float(best_row.val_macro_f1),
                   best_checkpoint=trainer.state.best_model_checkpoint,
                   stopped_early=int(epochs.epoch.max()) < cfg["num_epochs"])

    # Test predictions only now, with the epoch chosen on validation.
    val_probs = softmax(trainer.predict(datasets["validation"]).predictions)
    test_probs = softmax(trainer.predict(datasets["test"]).predictions)
    val_m, test_m = save_outputs(run_name, f"{spec['display']} (seed {seed})", val_probs, test_probs)
    summary.update(validation_metrics=val_m, test_metrics=test_m)

    best_dir = run_ckpt / "best_model"
    if seed == PRIMARY_SEED:
        trainer.save_model(str(best_dir)); TOKENIZERS[model_key].save_pretrained(str(best_dir))
        write_json(best_dir / "label_mapping.json",
                   {"label2id": LABEL2ID, "id2label": {str(i): n for i, n in ID2LABEL.items()}})
        write_json(best_dir / "preprocessing_config.json", {
            "task": "Subtask B - Hate Speech Detection (binary setup)", "language": "English",
            "input_column": TEXT_COLUMN, "text_input": "Raw comment text, no cleaning",
            "max_length": cfg["max_length"], "truncation": True, "padding": "dynamic (longest in batch)",
            "tokenizer": spec["hf_id"], "label_note": "0 = not_hate (no); 1 = hate (yes_implicit or yes_explicit)"})
        summary["saved_model_dir"] = str(best_dir)
        summary["model_manager_check"] = check_with_model_manager(model_key, best_dir, test_probs, cfg)
    for ckpt in run_ckpt.glob("checkpoint-*"):
        shutil.rmtree(ckpt, ignore_errors=True)
    summary["status"] = "completed"
    write_json(summary_path, summary)
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary

def run_all_seeds(model_key):
    runs = [run_experiment(model_key, s) for s in SEEDS]
    table = pd.DataFrame([{"seed": r["seed"], "best_epoch": r["best_epoch"], "precision": r.get("precision_used"),
                           "val_macro_f1": r["validation_metrics"]["macro_f1"],
                           **{f"test_{k}": r["test_metrics"][k] for k in
                              ("accuracy", "macro_precision", "macro_recall", "macro_f1")}} for r in runs])
    table.to_csv(RESULTS_DIR / "metrics" / f"{model_key}_all_seeds.csv", index=False)
    display(table.round(4))
    return runs
"""

ROBERTA_HEAD_CODE = r"""
roberta_config = AutoConfig.from_pretrained(MODEL_SPECS[MODEL_KEY]["hf_id"])
pretrained_labels = {int(k): str(v).upper() for k, v in roberta_config.id2label.items()}
print("Pretrained id2label:", pretrained_labels)
head_matches = pretrained_labels == {0: "NOT-HATE", 1: "HATE"}
if SMOKE_TEST:  # the tiny test model has placeholder labels; force this path so its code runs
    head_matches = True
MODEL_SPECS[MODEL_KEY]["reuse_pretrained_head"] = head_matches
print("Pretrained head reused:", head_matches)
write_json(RESULTS_DIR / "configs" / f"{MODEL_KEY}_pretrained_labels.json",
           {"hf_id": MODEL_SPECS[MODEL_KEY]["hf_id"], "id2label": pretrained_labels, "reuse_pretrained_head": head_matches})

def evaluate_pretrained_head():
    run_name = f"{MODEL_KEY}_pretrained_head"
    summary_path = RESULTS_DIR / "metrics" / f"{run_name}_summary.json"
    if summary_path.exists() and not FORCE_RERUN:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if not head_matches:
        print("Skipped: pretrained labels do not match ours.")
        return None
    tokenizer = TOKENIZERS[MODEL_KEY]
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_SPECS[MODEL_KEY]["hf_id"])
    args = TrainingArguments(output_dir=str(CHECKPOINT_DIR / run_name), report_to="none",
                             per_device_eval_batch_size=TRAIN_CONFIG["eval_batch_size"],
                             fp16=USE_FP16, bf16=USE_BF16, use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tokenizer))
    probs = {name: softmax(trainer.predict(encode(tokenizer, frame, TRAIN_CONFIG["max_length"])).predictions)
             for name, frame in (("validation", val_df), ("test", test_df))}
    name = "Twitter RoBERTa, pretrained head (no fine-tuning)"
    val_m, test_m = save_outputs(run_name, name, probs["validation"], probs["test"])
    summary = {"run": run_name, "model": name, "hf_id": MODEL_SPECS[MODEL_KEY]["hf_id"], "status": "completed",
               "max_length": TRAIN_CONFIG["max_length"], "environment": ENVIRONMENT,
               "validation_metrics": val_m, "test_metrics": test_m}
    write_json(summary_path, summary)
    return summary

pretrained_head_summary = evaluate_pretrained_head()
"""

NEW_HEAD_CODE = r"""
MODEL_SPECS[MODEL_KEY]["reuse_pretrained_head"] = False   # no classification head in the checkpoint
"""

RUN_CODE = r"""
runs = run_all_seeds(MODEL_KEY)
"""

EVAL_MD = r"""
## 9. Validation and test evaluation

Validation metrics come from the epoch selected on validation; test metrics from the single test prediction after training. Comparison with the baselines and the other transformers is in `05_comparison_error_analysis.ipynb`.
"""

EVAL_CODE = r"""
from IPython.display import Image

run = f"{MODEL_KEY}_seed{PRIMARY_SEED}"
summary = json.loads((RESULTS_DIR / "metrics" / f"{run}_summary.json").read_text(encoding="utf-8"))
print(f"seed {PRIMARY_SEED}: best epoch {summary['best_epoch']} of {summary['epochs_trained']} | "
      f"precision {summary.get('precision_used')} | validation macro-F1 {summary['validation_metrics']['macro_f1']:.4f} | "
      f"test macro-F1 {summary['test_metrics']['macro_f1']:.4f}")
print("Warnings recorded:", len(summary["warnings"]))
display(pd.read_csv(RESULTS_DIR / "logs" / f"{run}_epochs.csv").round(4))
print((RESULTS_DIR / "metrics" / f"{run}_test_classification_report.txt").read_text(encoding="utf-8"))
display(Image(str(RESULTS_DIR / "figures" / f"{run}_training_curves.png")))
display(Image(str(RESULTS_DIR / "figures" / f"{run}_test_confusion_matrix.png")))

seeds = pd.read_csv(RESULTS_DIR / "metrics" / f"{MODEL_KEY}_all_seeds.csv")
print("Test macro-F1 over seeds: mean {:.4f}, sd {:.4f}".format(
    seeds.test_macro_f1.mean(), seeds.test_macro_f1.std(ddof=1) if len(seeds) > 1 else 0.0))

# Errors of the primary-seed run by the original three-class label (for yes_*: recall of the hate class).
pred = pd.read_csv(RESULTS_DIR / "predictions" / f"{run}_test_predictions.tsv", sep="\t")
by_label = (pred.pred_bin == pred.true_bin).groupby(pred.hate_speech).agg(["mean", "size"])
by_label.columns = ["share_correct", "n"]
by_label.to_csv(RESULTS_DIR / "error_analysis" / f"{run}_accuracy_by_original_label.csv")
display(by_label.round(3))
"""

EXPORT_MD = r"""
## 10. Export this model's outputs

Everything this notebook produced is under `RESULTS_DIR` (`results/english_transformers/__KIND__/`). The cell zips it as `__KIND___results.zip`: Colab downloads it; on Kaggle it is in the version's **Output** tab. Copy its contents into `results/english_transformers/__KIND__/` on the repository branch. Model weights (`CHECKPOINT_DIR/__KIND___seed42/best_model/`) are not committed to Git.

A real run's `configs/environment.json` shows a GPU name and `"smoke_test": false`.
"""

EXPORT_CODE = r"""
index = [{"file": str(p.relative_to(RESULTS_DIR)).replace("\\", "/"), "bytes": p.stat().st_size}
         for p in sorted(RESULTS_DIR.rglob("*")) if p.is_file()]
pd.DataFrame(index).to_csv(RESULTS_DIR / "artifact_index.csv", index=False)
if NOTEBOOK_KIND != "comparison":
    write_json(RESULTS_DIR / "configs" / "saved_models.json",
               {"checkpoint_dir": str(CHECKPOINT_DIR),
                "models": sorted(str(p) for p in CHECKPOINT_DIR.glob(f"{NOTEBOOK_KIND}_*/best_model"))})
if SMOKE_TEST:
    (RESULTS_DIR / "SMOKE_TEST_NOT_RESULTS.txt").write_text(
        "SMOKE_TEST output: tiny random models on a few rows. Not experiment results.\n", encoding="utf-8")
archive_name = f"SMOKE_TEST_NOT_RESULTS_{NOTEBOOK_KIND}" if SMOKE_TEST else f"{NOTEBOOK_KIND}_results"
archive_dir = KAGGLE_WORKING if (IN_KAGGLE and not SMOKE_TEST) else RESULTS_ROOT
archive = shutil.make_archive(str(archive_dir / archive_name), "zip", RESULTS_DIR)
print("Archive:", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
elif IN_KAGGLE:
    print("Kaggle: download it from this version's Output tab.")
"""

# ----------------------------------------------------------------------------- comparison cells
COMP_INTRO = r"""
# English transformers — comparison and error analysis (binary setup)

Collects the outputs of the four model notebooks and compares them with the group's English baselines on the **same 598 test comments**, with the same binary label mapping and macro averaging. Runs on CPU; no GPU needed.

| Notebook | Model | Outputs read from |
|---|---|---|
| `01_twitter_roberta.ipynb` | `cardiffnlp/twitter-roberta-base-hate-latest` | `results/english_transformers/twitter_roberta/` |
| `02_deberta_v3.ipynb` | `microsoft/deberta-v3-base` | `results/english_transformers/deberta_v3/` |
| `03_hatebert.ipynb` | `GroNLP/hateBERT` | `results/english_transformers/hatebert/` |
| `04_mdeberta_v3.ipynb` | `microsoft/mdeberta-v3-base` | `results/english_transformers/mdeberta_v3/` |

Each model folder is looked for in this notebook's results folder, in the repository, and (Kaggle) under `/kaggle/input/` — attach the four model notebooks' outputs with `Add Input → Your Work`. Models without results are listed and skipped.

**Label setup:** `no` → `not_hate`; `yes_implicit`, `yes_explicit` → `hate`. Binary macro-F1, not the official three-class Subtask B score.
"""

COMP_FIND_CODE = r"""
MODEL_KEYS = __MODEL_KEYS__
SEEDS, PRIMARY_SEED = [42, 43, 44], 42
if SMOKE_TEST:
    SEEDS = [42]

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def find_model_dir(key):
    candidates = [RESULTS_ROOT / key, INPUT_ROOT / "results" / "english_transformers" / key]
    if KAGGLE_INPUT.exists():
        candidates += sorted(KAGGLE_INPUT.glob(f"**/results/english_transformers/{key}"))
    for c in candidates:
        if (c / "metrics" / f"{key}_seed{PRIMARY_SEED}_summary.json").exists():
            return c
    return None

MODEL_DIRS = {k: find_model_dir(k) for k in MODEL_KEYS}
for k, d in MODEL_DIRS.items():
    print(f"{k:16s}", d if d else "NOT FOUND - skipped")
MODEL_DIRS = {k: d for k, d in MODEL_DIRS.items() if d is not None}
if not MODEL_DIRS:
    raise FileNotFoundError("No model results found. Run the model notebooks first (see the table above).")

def summary_of(key, run):
    return json.loads((MODEL_DIRS[key] / "metrics" / f"{run}_summary.json").read_text(encoding="utf-8"))

ENV_USED = {k: json.loads((d / "configs" / "environment.json").read_text(encoding="utf-8")) for k, d in MODEL_DIRS.items()}
for k, env in ENV_USED.items():
    if env.get("smoke_test") and not SMOKE_TEST:
        raise ValueError(f"{k}: results come from SMOKE_TEST mode and are not real results.")
display(pd.DataFrame(ENV_USED).T[["gpu", "mixed_precision", "torch", "transformers", "smoke_test"]])
"""

COMP_TABLE_MD = r"""
## Comparison on the test set

Baselines: `results/english_transformers/metrics/baselines_reproduced.json` (the baselines' own code re-run on the same split; every saved test score reproduced). Differences to keep in mind: baselines use cleaned lowercased text and are refit on train + validation; the transformers use raw text, train on train only and use validation to pick the epoch.

**Significance.** For each primary-seed transformer: exact McNemar test against the best baseline (word + char TF-IDF Logistic Regression, the group's `models/english/model_ENG.joblib`) and a paired bootstrap (2,000 resamples of the test comments) 95% interval for the macro-F1 difference.
"""

COMP_TABLE_CODE = r"""
from scipy.stats import binomtest
from sklearn.metrics import f1_score

METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
baseline_report = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
rows = [{"model": f"Baseline: {r['model']}", "type": "baseline (reproduced)", "seeds": "-",
         **{m: r[f"test_{m}"] for m in METRICS}} for r in baseline_report["results"].values()]
if "twitter_roberta" in MODEL_DIRS and (MODEL_DIRS["twitter_roberta"] / "metrics" / "twitter_roberta_pretrained_head_summary.json").exists():
    z = summary_of("twitter_roberta", "twitter_roberta_pretrained_head")["test_metrics"]
    rows.append({"model": "Twitter RoBERTa, pretrained head (no fine-tuning)", "type": "transformer, zero-shot",
                 "seeds": "-", **{m: z[m] for m in METRICS}})
per_seed = []
for key in MODEL_DIRS:
    runs = [summary_of(key, f"{key}_seed{s}") for s in SEEDS
            if (MODEL_DIRS[key] / "metrics" / f"{key}_seed{s}_summary.json").exists()]
    for r in runs:
        per_seed.append({"model_key": key, "model": r["model"], "seed": r["seed"], "precision": r.get("precision_used"),
                         "best_epoch": r["best_epoch"], "val_macro_f1": r["validation_metrics"]["macro_f1"],
                         **{f"test_{m}": r["test_metrics"][m] for m in METRICS}})
    primary = next(r for r in runs if r["seed"] == PRIMARY_SEED)
    rows.append({"model": f"{primary['model']}, seed {PRIMARY_SEED}", "type": "transformer, fine-tuned",
                 "seeds": str(PRIMARY_SEED), **{m: primary["test_metrics"][m] for m in METRICS}})
    vals = pd.DataFrame([r["test_metrics"] for r in runs])[list(METRICS)]
    rows.append({"model": f"{primary['model']}, mean ± sd over {len(runs)} seeds", "type": "transformer, fine-tuned",
                 "seeds": ",".join(str(r["seed"]) for r in runs),
                 **{m: f"{vals[m].mean():.4f} ± {(vals[m].std(ddof=1) if len(runs) > 1 else 0):.4f}" for m in METRICS}})

comparison = pd.DataFrame(rows)
if SMOKE_TEST:
    comparison.insert(0, "WARNING", "SMOKE_TEST_NOT_RESULTS")
comparison.to_csv(RESULTS_DIR / "metrics" / "comparison_test.csv", index=False)
pd.DataFrame(per_seed).to_csv(RESULTS_DIR / "metrics" / "transformers_all_seeds.csv", index=False)
fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else v
lines = ["| Model | Type | Accuracy | Precision (macro) | Recall (macro) | Macro F1 |", "|---|---|---:|---:|---:|---:|"]
lines += [f"| {r.model} | {r.type} | {fmt(r.accuracy)} | {fmt(r.macro_precision)} | {fmt(r.macro_recall)} | {fmt(r.macro_f1)} |"
          for r in comparison.itertuples()]
if SMOKE_TEST:
    lines[:0] = ["**SMOKE_TEST_NOT_RESULTS: tiny random models on a few rows. Not experiment results.**", ""]
(RESULTS_DIR / "metrics" / "comparison_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
display(comparison)
display(pd.DataFrame(per_seed).round(4))
"""

COMP_SIG_CODE = r"""
def load_pred(path):
    frame = pd.read_csv(path, sep="\t", dtype={"StereoQueerEval_id": str}).set_index("StereoQueerEval_id")
    if "pred_label" not in frame:  # baseline prediction files store only the 0/1 columns
        frame["pred_label"] = frame["pred_bin"].map(ID2LABEL)
    return frame

BEST_BASELINE = "logreg_word_char"
base = load_pred(BASELINE_PREDICTIONS / f"baseline_{BEST_BASELINE}_test_predictions.tsv")
preds = {key: load_pred(MODEL_DIRS[key] / "predictions" / f"{key}_seed{PRIMARY_SEED}_test_predictions.tsv")
         for key in MODEL_DIRS}
test_ids = next(iter(preds.values())).index
base = base.loc[test_ids]  # all 598 test comments (fewer only in SMOKE_TEST)
rng = np.random.default_rng(PRIMARY_SEED)
boot_idx = rng.integers(0, len(base), size=(2000, len(base)))
y, pb = base["true_bin"].to_numpy(), base["pred_bin"].to_numpy()
tests = []
for key, p in preds.items():
    p = p.loc[test_ids]
    assert (p["true_bin"].to_numpy() == y).all()
    pt = p["pred_bin"].to_numpy()
    t_right, b_right = int(((pt == y) & (pb != y)).sum()), int(((pt != y) & (pb == y)).sum())
    diffs = np.array([f1_score(y[i], pt[i], average="macro") - f1_score(y[i], pb[i], average="macro") for i in boot_idx])
    tests.append({"model": key, "vs": f"baseline {BEST_BASELINE}",
                  "macro_f1_difference": f1_score(y, pt, average="macro") - f1_score(y, pb, average="macro"),
                  "bootstrap_95ci_low": float(np.percentile(diffs, 2.5)),
                  "bootstrap_95ci_high": float(np.percentile(diffs, 97.5)),
                  "only_transformer_correct": t_right, "only_baseline_correct": b_right,
                  "mcnemar_exact_p": float(binomtest(t_right, t_right + b_right, 0.5).pvalue) if t_right + b_right else 1.0})
significance = pd.DataFrame(tests)
significance.to_csv(RESULTS_DIR / "metrics" / "significance_vs_best_baseline.csv", index=False)
display(significance.round(4))
"""

COMP_ERR_MD = r"""
## Error analysis

1. Share correct by the **original label** — do models miss implicit hate more than explicit hate?
2. Error rates by the `stereotype` annotation.
3. Overlap of errors between the transformers and the best baseline.
4. `manual_review_misclassified.tsv`: comments misclassified by at least one transformer, with every model's prediction and empty `error_category` / `notes` columns for **manual** coding (explicit hate, implicit hate, stereotype, sarcasm/irony, context-dependent, LGBTQIA+ terminology, ambiguous annotation). Categories are assigned by reading the comments; a wrong prediction may also reflect an ambiguous gold label.
"""

COMP_ERR_CODE = r"""
all_preds = {"baseline_logreg_word_char": base, **{k: p.loc[test_ids] for k, p in preds.items()}}
gold = data.set_index("StereoQueerEval_id").loc[test_ids]

by_label = pd.DataFrame({name: (p["pred_bin"] == p["true_bin"]).groupby(gold["hate_speech"]).mean()
                         for name, p in all_preds.items()})
by_label.insert(0, "n", gold["hate_speech"].value_counts())
by_label.to_csv(RESULTS_DIR / "error_analysis" / "accuracy_by_original_label.csv")
print("Share correct by original label (for yes_*: recall of the hate class):")
display(by_label.round(3))

by_stereo = pd.DataFrame({name: (p["pred_bin"] != p["true_bin"]).groupby([gold["stereotype"], gold["hate_speech"]]).mean()
                          for name, p in all_preds.items()})
by_stereo.insert(0, "n", gold.groupby(["stereotype", "hate_speech"]).size())
by_stereo.to_csv(RESULTS_DIR / "error_analysis" / "error_rate_by_stereotype_and_label.csv")
print("Error rate by stereotype annotation and original label:")
display(by_stereo.round(3))

wrong = pd.DataFrame({name: p["pred_bin"] != p["true_bin"] for name, p in all_preds.items()})
overlap = wrong.value_counts().rename("n_comments").reset_index()
overlap.to_csv(RESULTS_DIR / "error_analysis" / "error_overlap.csv", index=False)
keys = list(preds)
print(f"Wrong for all {len(keys)} transformers: {int(wrong[keys].all(axis=1).sum())}; "
      f"and also for the baseline: {int(wrong.all(axis=1).sum())}")

review = gold[["yt_title", "yt_comment", "hate_speech", "stereotype", "target"]].copy()
for name, p in all_preds.items():
    review[f"{name}_pred"] = p["pred_label"]
    if "prob_hate" in p:
        review[f"{name}_prob_hate"] = p["prob_hate"]
review["n_transformers_wrong"] = wrong[keys].sum(axis=1)
review["baseline_wrong"] = wrong["baseline_logreg_word_char"]
review = review[review["n_transformers_wrong"] > 0].copy()
review["error_type"] = np.where(review["hate_speech"] == "no", "false_positive", "false_negative")
review["error_category"] = ""
review["notes"] = ""
review = review.sort_values(["n_transformers_wrong", "error_type", "hate_speech"], ascending=[False, True, True])
review.to_csv(RESULTS_DIR / "error_analysis" / "manual_review_misclassified.tsv", sep="\t")
print(f"{len(review)} comments misclassified by at least one transformer.")
display(review.groupby(["n_transformers_wrong", "error_type"]).size().rename("n").to_frame())
"""


def model_notebook(key):
    spec = MODELS[key]
    vals = {"KIND": key, "HF_ID": spec["hf_id"], "DISPLAY": spec["display"], "SMOKE_ID": spec["smoke_id"]}
    cells = [
        md(f"""# {spec['display']} — English StereoQueerEval Subtask B (binary setup)

## 1. Overview

Notebook {spec['number']} of the English transformer experiments (branch `Manthan`). It fine-tunes **`{spec['hf_id']}`** and writes only to `results/english_transformers/{key}/`. Comparison with the baselines and the other models: `05_comparison_error_analysis.ipynb`. All four model notebooks share the same data, split, labels, hyperparameters, seeds and evaluation code; they are generated from `build_notebooks.py`.

**Fair comparison.** Same 598 test comments as the English baselines (split reproduced and verified by `data/english/verify_baseline_split.py`), same binary label mapping, same metric (`f1_score(average="macro")`). Model selection uses validation only; test is predicted once per run, after training.

**Run on Colab:** `Runtime → Change runtime type → T4 GPU`, then `Run all` (outputs on Google Drive; re-run after a disconnect to resume).
**Run on Kaggle:** `Accelerator → GPU T4 x2`, `Internet → On`, then `Save Version → Save & Run All (Commit)`; download `{key}_results.zip` from the version's Output tab."""),
        md(SETUP_MD), code(fill(SETUP_CODE, **vals)),
        md(DATA_MD), code(DATA_CODE),
        md("## 4. GPU and environment"), code(ENV_CODE),
        md(CONFIG_MD), code(fill(CONFIG_CODE, **vals)),
        md(TOKEN_MD), code(TOKEN_CODE),
        md(HELPERS_MD), code(HELPERS_CODE),
        md(f"## 8. {spec['display']}: model and fine-tuning\n\n{spec['card']}"),
        code(ROBERTA_HEAD_CODE if key == "twitter_roberta" else NEW_HEAD_CODE),
        code(RUN_CODE),
        md(EVAL_MD), code(EVAL_CODE),
        md(fill(EXPORT_MD, **vals)), code(EXPORT_CODE),
    ]
    return cells


def comparison_notebook():
    vals = {"KIND": "comparison"}
    setup = SETUP_CODE.replace('NOTEBOOK_KIND = "__KIND__"', 'NOTEBOOK_KIND = "comparison"')
    cells = [
        md(COMP_INTRO), md(SETUP_MD), code(setup),
        md("## Data"), code(DATA_CODE),
        md("## Model results found"),
        code(COMP_FIND_CODE.replace("__MODEL_KEYS__", repr(ORDER))),
        md(COMP_TABLE_MD), code(COMP_TABLE_CODE), code(COMP_SIG_CODE),
        md(COMP_ERR_MD), code(COMP_ERR_CODE),
        md(fill(EXPORT_MD, **vals).replace("Model weights (`CHECKPOINT_DIR/comparison_seed42/best_model/`) are not committed to Git.\n\n", "")),
        code(EXPORT_CODE),
    ]
    return cells


def write(cells, name, gpu):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    if gpu:
        nb.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
    nb.cells = cells
    path = HERE / name
    nbf.write(nb, path)
    return path


def main():
    out = []
    for key in ORDER:
        out.append(write(model_notebook(key), f"{MODELS[key]['number']}_{key}.ipynb", gpu=True))
    out.append(write(comparison_notebook(), "05_comparison_error_analysis.ipynb", gpu=False))
    for p in out:
        print(p.name)


if __name__ == "__main__":
    sys.exit(main())
