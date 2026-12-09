"""Build notebooks/english_hf_3class_06_final_full_data.ipynb.

Run from the repository root:

    python notebooks/english_hf_3class_final_build_notebook.py

The notebook retrains the four three-class English transformers ONCE each on all 2,989 labelled
comments (train + validation + test), to produce the weights to use on the official test set when
it is released. Settings are fixed in advance from the three-class experiments, not tuned here:

  * hyperparameters: copied from each model's seed-42 run config
    (output/english/three_class/<model>/configs/<model>_seed42_config.json);
  * number of epochs: the epoch that seed-42 run selected by validation macro-F1
    (best_epoch in output/english/three_class/<model>/metrics/<model>_seed42_summary.json),
    because there is no validation set left for early stopping;
  * seed 42, labels no(0) / yes_explicit(1) / yes_implicit(2), raw yt_comment.

No data is held out, so the notebook reports NO test score; scores for these models are the
three-class experiment results. It writes one zip per model (weights, tokenizer, label mapping,
preprocessing and training summary) to /kaggle/working/.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).absolute().parent / "english_hf_3class_06_final_full_data.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# English three-class transformers: final training on all labelled data

Retrains **Twitter RoBERTa, DeBERTa-v3-base, HateBERT and mDeBERTa-v3-base** once each on **all 2,989 labelled English comments** (train + validation + test of the experiments), on the official labels `no` / `yes_explicit` / `yes_implicit`. These are the weights to use for predictions on the official test set when it is released.

**Nothing is tuned here.** Each model uses the hyperparameters of its three-class seed-42 run and trains for the epoch that run selected on validation macro-F1 (there is no validation set left for early stopping). Seed 42.

**No test score.** No labelled data is held out, so this notebook reports only training loss and a training-set fit check. The models' expected performance is the three-class experiment results (`output/english/three_class/README.md`).

**Outputs** (in `/kaggle/working/`, saved with the notebook version): `<model>_3class_full.zip` for each model, containing the weights (`model.safetensors`), tokenizer, `label_mapping.json`, `preprocessing_config.json` and `training_summary.json`, plus `final_training_summary.json` for all four.

Run on Kaggle with a GPU (T4) and Internet on: **Run All**, then **Save Version → Quick Save** with *Save output for this version* on. About 15–20 minutes.
"""

SETUP = r'''
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"   # code check only (tiny random models); keep off for real runs
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
REPO_URL = "https://github.com/siddd26/rcs-subtask2.git"
REPO_BRANCH = "main"
WORK = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")) if IN_KAGGLE else Path(os.environ.get("FINAL_OUT", "final_full_data_out"))
WORK.mkdir(parents=True, exist_ok=True)

if IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==4.57.6", "accelerate>=1.0", "sentencepiece", "protobuf"], check=True)

def find_repo_root(start):
    for path in (start, *start.parents):
        if (path / "data" / "english" / "english_subtask2.tsv").exists():
            return path
    return None

ROOT = find_repo_root(Path.cwd())
if ROOT is None and IN_KAGGLE:
    clone_dir = Path("/tmp/rcs-subtask2")   # outside /kaggle/working, so not saved as output
    if not clone_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(clone_dir)],
                       check=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    ROOT = find_repo_root(clone_dir)
if ROOT is None:
    raise FileNotFoundError("Repository not found: run from the repository or on Kaggle with Internet on.")
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"Repository: {ROOT} (commit {commit or 'unknown'}) | Kaggle: {IN_KAGGLE} | smoke test: {SMOKE_TEST}")
if SMOKE_TEST:
    print("\n*** SMOKE_TEST is ON: tiny random models, few rows. Outputs are NOT usable models. ***\n")
'''

CONFIG = r'''
import numpy as np
import pandas as pd
import torch

MODELS = {
    "twitter_roberta": {"hf_id": "cardiffnlp/twitter-roberta-base-hate-latest",
                        "smoke_id": "hf-internal-testing/tiny-random-RobertaForSequenceClassification"},
    "deberta_v3": {"hf_id": "microsoft/deberta-v3-base",
                   "smoke_id": "hf-internal-testing/tiny-random-DebertaV2ForSequenceClassification"},
    "hatebert": {"hf_id": "GroNLP/hateBERT",
                 "smoke_id": "hf-internal-testing/tiny-random-BertForSequenceClassification"},
    "mdeberta_v3": {"hf_id": "microsoft/mdeberta-v3-base",
                    "smoke_id": "hf-internal-testing/tiny-random-DebertaV2ForSequenceClassification"},
}
SEED = 42
RESULTS = ROOT / "output" / "english" / "three_class"
for key, spec in MODELS.items():
    run_cfg = json.loads((RESULTS / key / "configs" / f"{key}_seed42_config.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / key / "metrics" / f"{key}_seed42_summary.json").read_text(encoding="utf-8"))
    assert run_cfg["hf_id"] == spec["hf_id"], key
    hp = run_cfg["hyperparameters"]
    spec["hyperparameters"] = {k: hp[k] for k in ("max_length", "learning_rate", "train_batch_size",
                                                  "weight_decay", "warmup_ratio", "lr_scheduler")}
    spec["epochs"] = int(summary["best_epoch"])            # epoch chosen on validation in the seed-42 run
    spec["experiment_precision"] = summary.get("precision_used")
    spec["experiment_scores_seed42"] = {"validation_macro_f1": round(summary["best_validation_macro_f1"], 4),
                                        "test_macro_f1": round(summary["test_metrics"]["macro_f1"], 4)}
    if SMOKE_TEST:
        spec.update(hf_id=spec["smoke_id"], epochs=1)
        spec["hyperparameters"].update(max_length=32, train_batch_size=8)

ONLY = os.environ.get("MODEL_KEYS")                         # e.g. "hatebert,deberta_v3" to run a subset
if ONLY:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY.split(",")}
if SMOKE_TEST and not ONLY:
    MODELS = {k: MODELS[k] for k in ("twitter_roberta", "hatebert")}

USE_CUDA = torch.cuda.is_available()
ENVIRONMENT = {"torch": torch.__version__, "cuda": USE_CUDA,
               "gpu": torch.cuda.get_device_name(0) if USE_CUDA else None, "repo_commit": commit}
print(json.dumps({k: {x: v[x] for x in ("hf_id", "epochs", "hyperparameters", "experiment_scores_seed42")}
                  for k, v in MODELS.items()}, indent=2))
print(ENVIRONMENT)
'''

DATA = r'''
LABEL_NAMES = ["no", "yes_explicit", "yes_implicit"]       # organisers' scorer order
LABEL2ID = {n: i for i, n in enumerate(LABEL_NAMES)}
ID2LABEL = dict(enumerate(LABEL_NAMES))
TEXT_COLUMN = "yt_comment"                                  # raw comment, as in the experiments

data = pd.read_csv(ROOT / "data" / "english" / "english_subtask2.tsv", sep="\t", dtype=str, keep_default_na=False)
data["label_id"] = data["hate_speech"].map(LABEL2ID)
assert data["label_id"].notna().all() and len(data) == 2989 and data["StereoQueerEval_id"].is_unique
if SMOKE_TEST:
    data = data.groupby("label_id", group_keys=False).head(16).reset_index(drop=True)
print(len(data), "comments;", data["hate_speech"].value_counts().to_dict())
'''

TRAIN = r'''
import gc
import zipfile

from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings, self.labels = encodings, list(labels)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[i])
        return item

def encode(tokenizer, max_length):
    enc = tokenizer(data[TEXT_COLUMN].tolist(), truncation=True, max_length=max_length)
    return EncodedDataset(enc, data["label_id"].astype(int))

def train(key, spec, fp16):
    hp = spec["hyperparameters"]
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"])
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["hf_id"], num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True)
    args = TrainingArguments(
        output_dir=str(WORK / "tmp_checkpoints" / key), seed=SEED, data_seed=SEED,
        num_train_epochs=spec["epochs"], learning_rate=hp["learning_rate"],
        per_device_train_batch_size=hp["train_batch_size"], weight_decay=hp["weight_decay"],
        warmup_ratio=hp["warmup_ratio"], lr_scheduler_type=hp["lr_scheduler"],
        eval_strategy="no", save_strategy="no", logging_strategy="epoch",
        fp16=fp16, report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=encode(tokenizer, hp["max_length"]),
                      data_collator=DataCollatorWithPadding(tokenizer), processing_class=tokenizer)
    start = time.time()
    trainer.train()
    losses = [round(e["loss"], 6) for e in trainer.state.log_history if "loss" in e]
    return trainer, tokenizer, losses, time.time() - start

def predict_saved(folder, max_length, batch_size=64):
    """Reload the SAVED folder (fp32, as model_manager would) and predict every comment."""
    tok = AutoTokenizer.from_pretrained(folder)
    mdl = AutoModelForSequenceClassification.from_pretrained(folder).eval()
    device = "cuda" if USE_CUDA else "cpu"
    mdl.to(device)
    texts, preds = data[TEXT_COLUMN].tolist(), []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            preds.extend(mdl(**enc).logits.argmax(-1).cpu().tolist())
    del mdl
    return np.array(preds)

all_summaries = {}
for key, spec in MODELS.items():
    print(f"\n===== {key}: {spec['hf_id']}, {spec['epochs']} epochs =====")
    fp16 = USE_CUDA
    trainer, tokenizer, losses, seconds = train(key, spec, fp16)
    warnings_ = []
    if fp16 and not np.isfinite(losses).all():
        warnings_.append("fp16 produced a non-finite loss; retrained in fp32")
        del trainer; gc.collect(); torch.cuda.empty_cache()
        fp16 = False
        trainer, tokenizer, losses, seconds = train(key, spec, fp16)
    assert np.isfinite(losses).all(), f"{key}: non-finite training loss {losses}"

    folder = WORK / f"{key}_3class_full"
    shutil.rmtree(folder, ignore_errors=True)
    trainer.save_model(str(folder))
    tokenizer.save_pretrained(str(folder))
    del trainer; gc.collect()
    if USE_CUDA:
        torch.cuda.empty_cache()

    max_length = spec["hyperparameters"]["max_length"]
    pred = predict_saved(folder, max_length)
    fit = float(f1_score(data["label_id"].astype(int), pred, labels=[0, 1, 2], average="macro", zero_division=0))
    summary = {
        "model_key": key, "hf_id": spec["hf_id"], "task": "StereoQueerEval Subtask B, English, three-class",
        "trained_on": f"all {len(data)} labelled comments (train + validation + test of the experiments)",
        "seed": SEED, "epochs": spec["epochs"],
        "epochs_rule": "best_epoch of the three-class seed-42 run (chosen on validation macro-F1)",
        "hyperparameters": spec["hyperparameters"], "precision_used": "fp16" if fp16 else "fp32",
        "train_loss_by_epoch": losses, "train_seconds": round(seconds, 1), "warnings": warnings_,
        "training_set_macro_f1": round(fit, 4),
        "training_set_macro_f1_note": "fit on the training data itself; NOT a test score",
        "expected_performance": {"source": "output/english/three_class/README.md", "seed42": spec["experiment_scores_seed42"]},
        "environment": ENVIRONMENT, "smoke_test": SMOKE_TEST,
    }
    (folder / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (folder / "label_mapping.json").write_text(json.dumps(
        {"id2label": {str(i): n for i, n in ID2LABEL.items()}, "label2id": LABEL2ID, "hate_class_ids": [1, 2]},
        indent=2), encoding="utf-8")
    (folder / "preprocessing_config.json").write_text(json.dumps(
        {"text_column": TEXT_COLUMN, "preprocessing": "none (raw comment); the model's own tokenizer",
         "max_length": max_length, "truncation": True}, indent=2), encoding="utf-8")

    zip_path = WORK / f"{key}_3class_full.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(folder.iterdir()):
            zf.write(f, f"{key}_3class_full/{f.name}")
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        names = zf.namelist()
    assert any(n.endswith(("model.safetensors", "pytorch_model.bin")) for n in names), names
    shutil.rmtree(folder)                                   # keep only the zip in the saved output
    summary["zip"] = zip_path.name
    summary["zip_mb"] = round(zip_path.stat().st_size / 2**20, 1)
    all_summaries[key] = summary
    print(json.dumps({k: summary[k] for k in ("epochs", "precision_used", "train_loss_by_epoch",
                                              "train_seconds", "training_set_macro_f1", "zip_mb")}))

shutil.rmtree(WORK / "tmp_checkpoints", ignore_errors=True)
(WORK / "final_training_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
print("\nFINAL_DONE", sorted(p.name for p in WORK.glob("*_3class_full.zip")))
'''

SUMMARY = r'''
pd.DataFrame([{"model": k, "epochs": s["epochs"], "precision": s["precision_used"],
               "final_train_loss": s["train_loss_by_epoch"][-1], "train_seconds": s["train_seconds"],
               "training_set_macro_f1 (not a test score)": s["training_set_macro_f1"], "zip_mb": s["zip_mb"]}
              for k, s in all_summaries.items()])
'''

cells = [md(INTRO), md("## 1. Setup"), code(SETUP),
         md("## 2. Settings (fixed from the three-class experiments)"), code(CONFIG),
         md("## 3. Data: all labelled comments"), code(DATA),
         md("## 4. Train, save, reload check and zip each model"), code(TRAIN),
         md("## 5. Summary"), code(SUMMARY)]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"final-{i:02d}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", OUT)
