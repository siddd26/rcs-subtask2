"""Train the THREE-CLASS version of the English TF-IDF baseline (official Subtask B labels).

Run from the repository root:

    python data/english/train_baseline_three_class.py

The group's exported English baseline (models/english/model_ENG.joblib) is binary
(no -> 0; yes_implicit, yes_explicit -> 1). This script builds its three-class counterpart
with the same recipe, changing only the labels:

  * pipeline: Logistic Regression on word + character TF-IDF, the same pipeline as
    model_ENG.joblib (taken from data/english/verify_baseline_split.py, which reproduces
    notebooks/ENG/03_TaskB_Baseline_Modeling.ipynb);
  * text: the baselines' own cleaning (model_manager's English cleaner);
  * split: the baselines' train / validation / test split (1,793 / 598 / 598);
  * selection: C from the same grid chosen on validation three-class macro-F1, then refit
    on train + validation, as the original baselines do;
  * labels: 0 = no, 1 = yes_explicit, 2 = yes_implicit (organisers' scorer order);
  * metric: f1_score(..., labels=[0, 1, 2], average="macro", zero_division=0).

The pipeline is fixed in advance as the counterpart of the existing exported model; the test
set is used once, after training. All five baseline pipelines on three labels are reported in
output/english/three_class/comparison/metrics/baselines_three_class.csv.

Writes (nothing existing is overwritten):
    models/english/model_ENG_3class.joblib
    models/english/model_ENG_3class.json        labels, preprocessing, selection, scores
    output/english/three_class/baseline/        metrics, classification report, predictions

The saved model is checked by loading it through model_manager.HateSpeechModelManager with a
local registry and comparing all test predictions. (Since 2026-12-09 MODEL_REGISTRY's English
entry points to this model.)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).absolute().parents[2]
DATA = ROOT / "data" / "english"
MODEL_PATH = ROOT / "models" / "english" / "model_ENG_3class.joblib"
META_PATH = ROOT / "models" / "english" / "model_ENG_3class.json"
OUT = ROOT / "output" / "english" / "three_class" / "baseline"

sys.path.insert(0, str(ROOT))
from model_manager import HateSpeechModelManager  # noqa: E402

_spec = importlib.util.spec_from_file_location("verify_baseline_split", DATA / "verify_baseline_split.py")
vbs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vbs)   # pipelines and cleaning only; does not run the binary baselines

PIPELINE = "logreg_word_char"   # same pipeline as models/english/model_ENG.joblib
LABEL_NAMES = ["no", "yes_explicit", "yes_implicit"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}
LABEL_IDS = list(range(len(LABEL_NAMES)))


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0))


def load_splits():
    data = pd.read_csv(DATA / "english_subtask2.tsv", sep="\t", dtype=str, keep_default_na=False)
    order = pd.read_csv(DATA / "english_split_assignments.tsv", sep="\t", dtype=str)
    data["clean_text"] = data["yt_comment"].map(vbs.prep.baseline_clean_text)
    data["label_id"] = data["hate_speech"].map(LABEL2ID)
    assert data["label_id"].notna().all() and len(data) == 2989
    splits = {}
    for name in ("train", "validation", "test"):
        ids = order.loc[order["split"] == name].sort_values(
            "split_order", key=lambda s: s.astype(int))["StereoQueerEval_id"]
        splits[name] = data.set_index("StereoQueerEval_id").loc[ids].reset_index()
    assert {k: len(v) for k, v in splits.items()} == {"train": 1793, "validation": 598, "test": 598}
    return splits


def main() -> int:
    for path in (MODEL_PATH, META_PATH):
        if path.exists():
            raise FileExistsError(f"{path} exists; delete it first to retrain.")
    splits = load_splits()
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    grid, make = vbs.FACTORIES[PIPELINE]

    val_scores = []
    for value in grid:
        model = make(value).fit(tr["clean_text"], tr["label_id"])
        val_scores.append((macro_f1(va["label_id"], model.predict(va["clean_text"])), value))
    best_val, best_c = max(val_scores, key=lambda t: t[0])   # ties keep the first grid value
    trva = pd.concat([tr, va])
    model = make(best_c).fit(trva["clean_text"], trva["label_id"])
    assert list(model.classes_) == LABEL_IDS

    pred = model.predict(te["clean_text"])
    probs = model.predict_proba(te["clean_text"])
    y = te["label_id"].to_numpy()
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=LABEL_IDS, average="macro", zero_division=0)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=LABEL_IDS, zero_division=0)
    metrics = {
        "model": vbs.NAMES[PIPELINE] + ", three labels",
        "pipeline": PIPELINE, "grid_C": grid,
        "validation_macro_f1_by_C": {str(c): round(v, 4) for v, c in val_scores},
        "selected_C": best_c, "validation_macro_f1": round(best_val, 4),
        "fit_on": "train + validation (2,391 comments)",
        "test_accuracy": round(accuracy_score(y, pred), 4),
        "test_macro_precision": round(float(mp), 4), "test_macro_recall": round(float(mr), 4),
        "test_macro_f1": round(float(mf), 4),
        "test_binary_collapsed_macro_f1": round(float(f1_score(y > 0, pred > 0, average="macro")), 4),
        "per_class": {n: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, n in enumerate(LABEL_NAMES)},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, pred, labels=LABEL_IDS).tolist(),
    }
    assert abs(metrics["test_macro_f1"] - macro_f1(y, pred)) < 1e-4

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    OUT.mkdir(parents=True, exist_ok=True)

    # Check: load through the group's HateSpeechModelManager (local registry) and predict every
    # test comment from its raw text, so the manager's own cleaning is used.
    registry = {"EN": {"name": "English TF-IDF baseline (three-class)", "type": "sklearn_pipeline",
                       "path": str(MODEL_PATH), "preprocessor": "english",
                       "labels": dict(enumerate(LABEL_NAMES)), "hate_class_ids": [1, 2]}}
    manager = HateSpeechModelManager(registry=registry)
    results = [manager.predict(text, language="EN") for text in te["yt_comment"]]
    manager_labels = [res["prediction"] for res in results]
    same = int(sum(a == LABEL_NAMES[b] for a, b in zip(manager_labels, pred)))
    max_diff = max(abs(res["hate_score"] - float(pr[1] + pr[2])) for res, pr in zip(results, probs))
    metrics["model_manager_check"] = {"comments_checked": len(results), "same_label": same,
                                      "max_abs_difference_hate_score": round(max_diff, 6)}
    assert same == len(results), metrics["model_manager_check"]

    meta = {
        "file": "models/english/model_ENG_3class.joblib",
        "task": "StereoQueerEval Subtask B, English, three-class (official labels)",
        "type": "sklearn_pipeline (TF-IDF word 1-2 grams + char_wb 3-5 grams, Logistic Regression, class_weight=balanced)",
        "counterpart_of": "models/english/model_ENG.joblib (binary)",
        "labels": {str(i): n for i, n in enumerate(LABEL_NAMES)},
        "hate_class_ids": [1, 2],
        "preprocessor": "english (model_manager's English cleaner, as for model_ENG.joblib)",
        "model_manager_registry_entry": {k: v for k, v in registry["EN"].items() if k != "path"}
                                        | {"path": "models/english/model_ENG_3class.joblib"},
        "training": "C chosen on validation three-class macro-F1, refit on train + validation; "
                    "script data/english/train_baseline_three_class.py",
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
        "scores": {k: metrics[k] for k in ("selected_C", "validation_macro_f1", "test_accuracy",
                                           "test_macro_f1", "test_binary_collapsed_macro_f1")},
        "model_manager_check": metrics["model_manager_check"],
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (OUT / "baseline_three_class_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (OUT / "baseline_three_class_classification_report.txt").write_text(
        classification_report(y, pred, labels=LABEL_IDS, target_names=LABEL_NAMES, digits=4, zero_division=0),
        encoding="utf-8")
    out = te[["StereoQueerEval_id", "hate_speech"]].copy()
    out["true_id"], out["pred_id"] = y, pred
    out["pred_label"] = [LABEL_NAMES[i] for i in pred]
    for i, n in enumerate(LABEL_NAMES):
        out[f"prob_{n}"] = probs[:, i].round(6)
    out.to_csv(OUT / "baseline_three_class_test_predictions.tsv", sep="\t", index=False)
    print(json.dumps(meta["scores"], indent=2))
    print("model_manager check:", metrics["model_manager_check"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
