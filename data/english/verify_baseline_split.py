"""Check that the reproduced split matches the English baselines, and record their full metrics.

Run from the repository root after prepare_english_subtask2.py:

    python data/english/verify_baseline_split.py

Re-runs the five pipelines from notebooks/ENG/03_TaskB_Baseline_Modeling.ipynb with the
same settings (C/alpha grid chosen on validation, refit on train + validation) and
compares the test scores with the values saved in that notebook's outputs. The
notebook and the exported models in models/english/ are not touched.

Also loads the exported best baseline (models/english/model_ENG.joblib) through
model_manager.HateSpeechModelManager and checks that its test predictions are identical.

Writes output/english/metrics/baselines_reproduced.json and
output/english/predictions/baseline_<name>_test_predictions.tsv.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).absolute().parents[2]
DATA = ROOT / "data" / "english"
OUT = ROOT / "output" / "english"

sys.path.insert(0, str(ROOT))
from model_manager import HateSpeechModelManager  # noqa: E402

# The binary exported model (the API now uses the three-class model_ENG_3class.joblib).
BINARY_REGISTRY = {"EN": {"name": "English Hate Speech Model (binary)", "type": "sklearn_pipeline",
                          "path": "models/english/model_ENG.joblib", "preprocessor": "english",
                          "labels": {0: "Not Hate Speech", 1: "Hate Speech"}, "hate_class_ids": [1]}}


def prep_registry_path():
    return BINARY_REGISTRY["EN"]["path"]


spec = importlib.util.spec_from_file_location("prep", DATA / "prepare_english_subtask2.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

# Test scores printed in the saved outputs of notebooks/ENG/03_TaskB_Baseline_Modeling.ipynb.
NOTEBOOK_TEST = {
    "logreg_word": {"accuracy": 0.707, "macro_f1": 0.706, "roc_auc": 0.774},
    "linear_svm_word": {"accuracy": 0.697, "macro_f1": 0.696, "roc_auc": 0.769},
    "logreg_word_char": {"accuracy": 0.732, "macro_f1": 0.732, "roc_auc": 0.812},
    "complement_nb_word": {"accuracy": 0.711, "macro_f1": 0.711, "roc_auc": 0.796},
    "linear_svm_word_char": {"accuracy": 0.732, "macro_f1": 0.732, "roc_auc": 0.812},
}
NAMES = {
    "logreg_word": "Logistic Regression (word TF-IDF)",
    "linear_svm_word": "Linear SVM (word TF-IDF)",
    "logreg_word_char": "Logistic Regression (word + char TF-IDF)",
    "complement_nb_word": "Complement Naive Bayes (word TF-IDF)",
    "linear_svm_word_char": "Linear SVM (word + char TF-IDF)",
}


def word():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000)


def word_char():
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                 max_features=30000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                 max_features=30000)),
    ])


FACTORIES = {
    "logreg_word": ([0.1, 1, 10], lambda c: Pipeline([("tfidf", word()), ("classifier",
                    LogisticRegression(C=c, max_iter=1000, class_weight="balanced",
                                       random_state=42))])),
    "linear_svm_word": ([0.1, 1, 10], lambda c: Pipeline([("tfidf", word()), ("classifier",
                        LinearSVC(C=c, class_weight="balanced", random_state=42))])),
    "logreg_word_char": ([0.1, 1, 10], lambda c: Pipeline([("features", word_char()),
                         ("classifier", LogisticRegression(C=c, max_iter=1000,
                          class_weight="balanced", random_state=42))])),
    "complement_nb_word": ([0.1, 0.5, 1.0], lambda a: Pipeline([("tfidf", word()),
                           ("classifier", ComplementNB(alpha=a))])),
    "linear_svm_word_char": ([0.1, 1, 10], lambda c: Pipeline([("features", word_char()),
                             ("classifier", LinearSVC(C=c, class_weight="balanced",
                                                      random_state=42))])),
}


def main() -> int:
    data = pd.read_csv(DATA / "english_subtask2.tsv", sep="\t", dtype=str,
                       keep_default_na=False)
    order = pd.read_csv(DATA / "english_split_assignments.tsv", sep="\t", dtype=str)
    data["clean_text"] = data["yt_comment"].map(prep.baseline_clean_text)
    data["hate_speech_bin"] = data["hate_speech_bin"].astype(int)
    splits = {}
    for name in ("train", "validation", "test"):
        ids = order.loc[order["split"] == name].sort_values(
            "split_order", key=lambda s: s.astype(int))["StereoQueerEval_id"]
        splits[name] = data.set_index("StereoQueerEval_id").loc[ids].reset_index()
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    trva = pd.concat([tr, va])

    results, all_match, test_predictions = {}, True, {}
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    for key, (grid, make) in FACTORIES.items():
        val_scores = []
        for value in grid:
            model = make(value).fit(tr["clean_text"], tr["hate_speech_bin"])
            val_scores.append((f1_score(va["hate_speech_bin"],
                                        model.predict(va["clean_text"]),
                                        average="macro"), value))
        # Ties keep the first grid value, as the notebook's stable sort does.
        best_f1, best = max(val_scores, key=lambda t: t[0])
        model = make(best).fit(trva["clean_text"], trva["hate_speech_bin"])
        pred = model.predict(te["clean_text"])
        score = (model.decision_function(te["clean_text"]) if hasattr(model, "decision_function")
                 and not hasattr(model, "predict_proba")
                 else model.predict_proba(te["clean_text"])[:, 1])
        y = te["hate_speech_bin"]
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        mp, mr, mf, _ = precision_recall_fscore_support(y, pred, average="macro",
                                                        zero_division=0)
        res = {
            "model": NAMES[key],
            "selected_hyperparameter": best,
            "validation_macro_f1": round(best_f1, 4),
            "test_accuracy": round(accuracy_score(y, pred), 4),
            "test_macro_precision": round(mp, 4),
            "test_macro_recall": round(mr, 4),
            "test_macro_f1": round(mf, 4),
            "test_roc_auc": round(roc_auc_score(y, score), 4),
            "per_class": {lab: {"precision": round(p[i], 4), "recall": round(r[i], 4),
                                "f1": round(f[i], 4), "support": int(s[i])}
                          for i, lab in enumerate(["not_hate", "hate"])},
            "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, pred).tolist(),
        }
        nb = NOTEBOOK_TEST[key]
        res["matches_notebook_3dp"] = all(
            round(res[f"test_{m}"], 3) == nb[m] for m in ("accuracy", "macro_f1", "roc_auc"))
        all_match &= res["matches_notebook_3dp"]
        results[key] = res
        test_predictions[key] = pred
        pd.DataFrame({
            "StereoQueerEval_id": te["StereoQueerEval_id"], "hate_speech": te["hate_speech"],
            "true_bin": y, "pred_bin": pred, "score": score,
        }).to_csv(OUT / "predictions" / f"baseline_{key}_test_predictions.tsv", sep="\t",
                  index=False)
        print(f"{NAMES[key]:45s} acc={res['test_accuracy']:.3f} "
              f"F1={res['test_macro_f1']:.3f} AUC={res['test_roc_auc']:.3f} "
              f"match={res['matches_notebook_3dp']}")

    # Independent check with the repository's exported model (models/english/model_ENG.joblib,
    # word + char TF-IDF Logistic Regression fit on train + validation), loaded through
    # model_manager's own loader. Its test predictions must equal the re-run's.
    exported = HateSpeechModelManager(registry=BINARY_REGISTRY)._load_model("EN")["model"]
    exported_pred = exported.predict(te["clean_text"])
    exported_check = {
        "model_file": prep_registry_path(),
        "test_macro_f1": round(f1_score(te["hate_speech_bin"], exported_pred, average="macro"), 4),
        "identical_to_rerun_logreg_word_char": bool(
            (exported_pred == test_predictions["logreg_word_char"]).all()),
    }
    all_match &= exported_check["identical_to_rerun_logreg_word_char"]
    print("Exported models/english/model_ENG.joblib:", exported_check)

    report = {
        "purpose": "Re-run of the existing English baselines on the reproduced split, "
                   "to verify split identity and record full metrics. Not new baselines.",
        "all_match_notebook": all_match,
        "split_rows": {k: len(v) for k, v in splits.items()},
        "exported_model_check": exported_check,
        "results": results,
    }
    (OUT / "metrics" / "baselines_reproduced.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
