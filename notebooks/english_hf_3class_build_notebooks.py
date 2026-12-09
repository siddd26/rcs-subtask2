"""Generate the THREE-CLASS English transformer notebooks (official Subtask B labels).

    python notebooks/english_hf_3class_build_notebooks.py

Writes, next to this file:
    english_hf_3class_01_twitter_roberta.ipynb ... english_hf_3class_04_mdeberta_v3.ipynb
        one GPU notebook per model; outputs only to output/english/three_class/<model_key>/
    english_hf_3class_05_comparison_error_analysis.ipynb
        CPU notebook; three-class TF-IDF baselines (the group's baseline recipe with three labels),
        comparison, significance tests, error analysis; writes output/english/three_class/comparison/

The binary notebooks and their builder (english_hf_build_notebooks.py) are not changed: this file
imports the binary builder's cells and changes only what the three labels need. Every replacement
is checked, so a change in the binary builder that breaks one stops this script instead of
silently producing a wrong notebook. Requires nbformat.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).absolute().parent
_spec = importlib.util.spec_from_file_location("binary_builder", HERE / "english_hf_build_notebooks.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
md, code, fill, write = B.md, B.code, B.fill, B.write


def sub(text, old, new, count=1):
    """Replace `old` exactly `count` times; fail loudly otherwise."""
    found = text.count(old)
    if found != count:
        raise ValueError(f"expected {count} occurrence(s), found {found}: {old[:80]!r}")
    return text.replace(old, new)


PREFIX = "english_hf_3class"
TITLE_SETUP = "three-class, official labels"

# ----------------------------------------------------------------------------- setup
SETUP_MD = sub(B.SETUP_MD, "repository `results/`", "repository `output/english/three_class/`")
SETUP_CODE = B.SETUP_CODE
SETUP_CODE = sub(SETUP_CODE,
                 'RESULTS_ROOT, CHECKPOINT_DIR = WORK_ROOT / "output" / "english", WORK_ROOT / "checkpoints"',
                 'RESULTS_ROOT, CHECKPOINT_DIR = WORK_ROOT / "output" / "english" / "three_class", WORK_ROOT / "checkpoints_three_class"')
SETUP_CODE = sub(SETUP_CODE,
                 'RESULTS_ROOT, CHECKPOINT_DIR = DRIVE_ROOT / "output" / "english", DRIVE_ROOT / "checkpoints"',
                 'RESULTS_ROOT, CHECKPOINT_DIR = DRIVE_ROOT / "output" / "english" / "three_class", DRIVE_ROOT / "checkpoints_three_class"')
SETUP_CODE = sub(SETUP_CODE,
                 'RESULTS_ROOT, CHECKPOINT_DIR = KAGGLE_WORKING / "output" / "english", KAGGLE_WORKING / "checkpoints"',
                 'RESULTS_ROOT, CHECKPOINT_DIR = KAGGLE_WORKING / "output" / "english" / "three_class", KAGGLE_WORKING / "checkpoints"')
SETUP_CODE = sub(SETUP_CODE,
                 'RESULTS_ROOT = INPUT_ROOT / "output" / "english"\n    CHECKPOINT_DIR = INPUT_ROOT / "outputs" / "english_transformer_checkpoints"',
                 'RESULTS_ROOT = INPUT_ROOT / "output" / "english" / "three_class"\n    CHECKPOINT_DIR = INPUT_ROOT / "outputs" / "english_transformer_checkpoints_three_class"')
SETUP_CODE = sub(SETUP_CODE, 'KAGGLE_INPUT.glob(f"**/output/english/{NOTEBOOK_KIND}")',
                 'KAGGLE_INPUT.glob(f"**/output/english/three_class/{NOTEBOOK_KIND}")')
SETUP_CODE = sub(SETUP_CODE,
                 'BASELINE_PREDICTIONS = INPUT_ROOT / "output" / "english" / "predictions"',
                 'BASELINE_PREDICTIONS = INPUT_ROOT / "output" / "english" / "predictions"\n'
                 'BINARY_RESULTS_ROOT = INPUT_ROOT / "output" / "english"   # the binary runs, read-only (for comparison)')

# ----------------------------------------------------------------------------- data
DATA_MD = r"""
## 3. Dataset loading and validation

`english_subtask2.tsv` holds all 2,989 English rows with the original columns unchanged, plus `hate_speech_bin` and `split` (the English baselines' split, verified in `data/english/DATASET_SUMMARY.md`).

**Label setup: the three official Subtask B labels.** `no` = 0, `yes_explicit` = 1, `yes_implicit` = 2, in the order used by the organisers' scorer (`task_b_evaluation.py`: `labels=["no", "yes_explicit", "yes_implicit"]`) and by the group's Dutch BERTje model. The main metric is the official **three-class macro-F1** (`f1_score(..., labels=[0, 1, 2], average="macro", zero_division=0)`), so scores are comparable with other three-class Subtask B results such as the Dutch BERTje score. Each run also reports a **binary-collapsed** macro-F1 (`no` vs `yes_*`) for comparison with the binary experiments in `output/english/`.

**Split.** The same 1,793 / 598 / 598 split as the binary experiments and the English baselines. It was stratified on the binary label, not on the three classes; the table below shows the three-class counts per split.
"""

DATA_CODE = B.DATA_CODE
DATA_CODE = sub(DATA_CODE, 'BINARY_MAP = {"no": 0, "yes_implicit": 1, "yes_explicit": 1}\nLABEL_NAMES = ["not_hate", "hate"]',
                'BINARY_MAP = {"no": 0, "yes_implicit": 1, "yes_explicit": 1}   # data check and binary-collapsed scores only\n'
                'LABEL_NAMES = ["no", "yes_explicit", "yes_implicit"]          # official Subtask B labels and order')
DATA_CODE = sub(DATA_CODE, 'assert (data["hate_speech"].map(BINARY_MAP) == data["hate_speech_bin"]).all()',
                'assert (data["hate_speech"].map(BINARY_MAP) == data["hate_speech_bin"]).all()\n'
                'data["label_id"] = data["hate_speech"].map(LABEL2ID).astype(int)')
DATA_CODE = sub(DATA_CODE, 'take = lambda df, n: df.groupby("hate_speech_bin", group_keys=False).head(n // 2)',
                'take = lambda df, n: df.groupby("label_id", group_keys=False).head(n // 3)')

CONFIG_CODE = sub(B.CONFIG_CODE, "USE_CLASS_WEIGHTS = False   # training classes 47/53 (ratio 1.12): close to balanced",
                  "USE_CLASS_WEIGHTS = False   # as in the binary runs (training classes about 47% no / 27% explicit / 26% implicit)")
TOKEN_CODE = sub(B.TOKEN_CODE, 'return EncodedDataset(enc, frame["hate_speech_bin"])', 'return EncodedDataset(enc, frame["label_id"])')

# ----------------------------------------------------------------------------- training / evaluation helpers
H = B.HELPERS_CODE
H = sub(H, "from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,",
        "from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,")
H = sub(H, "def write_json(path, obj):", "LABEL_IDS = list(ID2LABEL)   # [0, 1, 2]\n\ndef write_json(path, obj):")
H = sub(H, 'precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)',
        'precision_recall_fscore_support(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0)')
H = sub(H, "labels=[0, 1]", "labels=LABEL_IDS", count=4)
H = sub(H, '''def prediction_frame(frame, probs):
    pred = probs.argmax(axis=1)
    out = frame[["StereoQueerEval_id", "hate_speech", "hate_speech_bin", "stereotype", TEXT_COLUMN]].copy()
    out = out.rename(columns={"hate_speech_bin": "true_bin"})
    out["pred_bin"] = pred
    out["prob_hate"] = probs[:, 1].round(6)
    out["true_label"] = out["true_bin"].map(ID2LABEL)
    out["pred_label"] = out["pred_bin"].map(ID2LABEL)
    out["error_type"] = np.select([(out.true_bin == 0) & (pred == 1), (out.true_bin == 1) & (pred == 0)],
                                  ["false_positive", "false_negative"], "")
    return out''', '''def prediction_frame(frame, probs):
    pred = probs.argmax(axis=1)
    out = frame[["StereoQueerEval_id", "hate_speech", "stereotype", TEXT_COLUMN]].copy()
    out["true_id"] = frame["label_id"].to_numpy()
    out["pred_id"] = pred
    for i, name in ID2LABEL.items():
        out[f"prob_{name}"] = probs[:, i].round(6)
    out["prob_hate"] = (probs[:, 1] + probs[:, 2]).round(6)   # yes_explicit + yes_implicit
    out["true_label"] = out["true_id"].map(ID2LABEL)
    out["pred_label"] = out["pred_id"].map(ID2LABEL)
    out["true_bin"] = (out["true_id"] > 0).astype(int)           # binary view: no vs hate
    out["pred_bin"] = (out["pred_id"] > 0).astype(int)
    out["error_type"] = np.select(
        [(out.true_id == 0) & (out.pred_id > 0), (out.true_id > 0) & (out.pred_id == 0),
         (out.true_id > 0) & (out.pred_id > 0) & (out.true_id != out.pred_id)],
        ["false_positive", "false_negative", "explicit_implicit_confusion"], "")
    return out''')
H = sub(H, 'fig, ax = plt.subplots(figsize=(4.2, 3.6))', 'fig, ax = plt.subplots(figsize=(5.2, 4.4))')
H = sub(H, 'ax.set_xticks([0, 1], LABEL_NAMES); ax.set_yticks([0, 1], LABEL_NAMES)',
        'ax.set_xticks(LABEL_IDS, LABEL_NAMES, rotation=20); ax.set_yticks(LABEL_IDS, LABEL_NAMES)')
H = sub(H, "classification_metrics(val_pred.true_bin, val_pred.pred_bin)", "classification_metrics(val_pred.true_id, val_pred.pred_id)")
H = sub(H, "test_m = classification_metrics(test_pred.true_bin, test_pred.pred_bin)",
        "test_m = classification_metrics(test_pred.true_id, test_pred.pred_id)\n"
        "    for m, p in ((val_m, val_pred), (test_m, test_pred)):\n"
        "        m[\"binary_collapsed_macro_f1\"] = float(f1_score(p.true_bin, p.pred_bin, labels=[0, 1], average=\"macro\", zero_division=0))")
H = sub(H, "classification_report(test_pred.true_bin, test_pred.pred_bin,", "classification_report(test_pred.true_id, test_pred.pred_id,", count=2)
H = sub(H, '{f"eval_{k}": test_m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}',
        '{f"eval_{k}": test_m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "binary_collapsed_macro_f1")}')
H = sub(H, 'spec["hf_id"], num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)',
        'spec["hf_id"], num_labels=len(LABEL_NAMES), id2label=ID2LABEL, label2id=LABEL2ID,\n'
        '            ignore_mismatched_sizes=True)   # Twitter RoBERTa\'s binary head is replaced by a 3-class head')
H = sub(H, '"hate_class_ids": [1]', '"hate_class_ids": [1, 2]')
H = sub(H, 'max(abs(r["hate_score"] - float(p[1]))', 'max(abs(r["hate_score"] - float(p[1] + p[2]))')
H = sub(H, '"label_setup": "binary: no->not_hate(0); yes_implicit, yes_explicit->hate(1)"',
        '"label_setup": "three-class (official): no(0), yes_explicit(1), yes_implicit(2)"')
H = sub(H, '"Subtask B - Hate Speech Detection (binary setup)"', '"Subtask B - Hate Speech Detection (three-class, official labels)"', count=2)
H = sub(H, '"num_labels": 2,', '"num_labels": len(LABEL_NAMES),')
H = sub(H, '"label_note": "0 = not_hate (no); 1 = hate (yes_implicit or yes_explicit)"',
        '"label_note": "0 = no; 1 = yes_explicit; 2 = yes_implicit (official Subtask B labels)"')
H = sub(H, '("accuracy", "macro_precision", "macro_recall", "macro_f1")}} for r in runs])',
        '("accuracy", "macro_precision", "macro_recall", "macro_f1", "binary_collapsed_macro_f1")}} for r in runs])')
HELPERS_CODE = H

NEW_HEAD_CODE = B.NEW_HEAD_CODE
ROBERTA_HEAD_CODE = r"""
MODEL_SPECS[MODEL_KEY]["reuse_pretrained_head"] = False   # the pretrained head is binary; a new 3-class head is trained
"""

EVAL_MD = sub(B.EVAL_MD, "`english_hf_05_comparison_error_analysis.ipynb`", f"`{PREFIX}_05_comparison_error_analysis.ipynb`")
EVAL_CODE = sub(B.EVAL_CODE, "# Errors of the primary-seed run by the original three-class label (for yes_*: recall of the hate class).",
                "# Recall of each official label for the primary-seed run, and the binary-collapsed score.")
EVAL_CODE = sub(EVAL_CODE, "by_label = (pred.pred_bin == pred.true_bin).groupby(pred.hate_speech).agg([\"mean\", \"size\"])",
                "by_label = (pred.pred_id == pred.true_id).groupby(pred.hate_speech).agg([\"mean\", \"size\"])")
EVAL_CODE = sub(EVAL_CODE, 'by_label.columns = ["share_correct", "n"]',
                'by_label.columns = ["share_correct", "n"]\n'
                'print("Binary-collapsed test macro-F1 (no vs hate):", round(summary["test_metrics"]["binary_collapsed_macro_f1"], 4))\n'
                'print("Errors by type:", pred.error_type.replace("", "correct").value_counts().to_dict())')

EXPORT_MD = sub(B.EXPORT_MD, "(`output/english/__KIND__/`)", "(`output/english/three_class/__KIND__/`)")
EXPORT_MD = sub(EXPORT_MD, "zips it as `__KIND___results.zip`", "zips it as `__KIND___three_class_results.zip`")
EXPORT_MD = sub(EXPORT_MD, "Copy its contents into `output/english/__KIND__/`", "Copy its contents into `output/english/three_class/__KIND__/`")
EXPORT_CODE = sub(B.EXPORT_CODE, 'f"SMOKE_TEST_NOT_RESULTS_{NOTEBOOK_KIND}" if SMOKE_TEST else f"{NOTEBOOK_KIND}_results"',
                  'f"SMOKE_TEST_NOT_RESULTS_three_class_{NOTEBOOK_KIND}" if SMOKE_TEST else f"{NOTEBOOK_KIND}_three_class_results"')

CARDS = {k: v["card"] for k, v in B.MODELS.items()}
for k in ("deberta_v3", "hatebert", "mdeberta_v3"):
    CARDS[k] = sub(CARDS[k], "a new 2-class head is added", "a new 3-class head is added")
CARDS["twitter_roberta"] = sub(
    CARDS["twitter_roberta"],
    "Its output order matches ours, so the next cell checks the downloaded config and, if it matches, fine-tunes from the existing head. The pretrained head is also scored **without fine-tuning** as a reference (no tuning, so scoring it on test does not leak).",
    "Its head has two outputs, so for the three official labels it is **replaced by a new 3-class head**; the rest of the network starts from the hate-tuned weights. A binary head cannot be scored on three classes, so there is no zero-shot reference here (its binary zero-shot score is in `english_hf_01_twitter_roberta.ipynb`).")


def model_notebook(key):
    spec = B.MODELS[key]
    vals = {"KIND": key, "HF_ID": spec["hf_id"], "DISPLAY": spec["display"], "SMOKE_ID": spec["smoke_id"]}
    return [
        md(f"""# {spec['display']} — English StereoQueerEval Subtask B ({TITLE_SETUP})

## 1. Overview

Three-class notebook {spec['number']} of the English transformer experiments. It fine-tunes **`{spec['hf_id']}`** on the three official labels (`no`, `yes_explicit`, `yes_implicit`) and writes only to `output/english/three_class/{key}/`. The binary experiments in `output/english/{key}/` are not touched. Comparison with three-class baselines and the other models: `{PREFIX}_05_comparison_error_analysis.ipynb`. All four three-class notebooks share the same data, split, labels, hyperparameters, seeds and evaluation code; they are generated from `english_hf_3class_build_notebooks.py`.

**Fair comparison.** Same 598 test comments as the binary experiments and the English baselines, same hyperparameters as the binary runs; only the labels differ. Main metric: the official three-class macro-F1. Model selection uses validation only; test is predicted once per run, after training.

**Run on Colab:** `Runtime → Change runtime type → T4 GPU`, then `Run all` (outputs on Google Drive; re-run after a disconnect to resume).
**Run on Kaggle:** `Accelerator → GPU T4 x2`, `Internet → On`, then `Save Version → Save & Run All (Commit)`; download `{key}_three_class_results.zip` from the version's Output tab."""),
        md(SETUP_MD), code(fill(SETUP_CODE, **vals)),
        md(DATA_MD), code(DATA_CODE),
        md("## 4. GPU and environment"), code(B.ENV_CODE),
        md(B.CONFIG_MD), code(fill(CONFIG_CODE, **vals)),
        md(B.TOKEN_MD), code(TOKEN_CODE),
        md(B.HELPERS_MD), code(HELPERS_CODE),
        md(f"## 8. {spec['display']}: model and fine-tuning\n\n{CARDS[key]}"),
        code(ROBERTA_HEAD_CODE if key == "twitter_roberta" else NEW_HEAD_CODE),
        code(B.RUN_CODE),
        md(EVAL_MD), code(EVAL_CODE),
        md(fill(EXPORT_MD, **vals)), code(EXPORT_CODE),
    ]


# ----------------------------------------------------------------------------- comparison notebook
COMP_INTRO = f"""
# English transformers — comparison and error analysis ({TITLE_SETUP})

Collects the outputs of the four three-class model notebooks and compares them on the **same 598 test comments** with the official three-class macro-F1. Runs on CPU; no GPU needed.

| Notebook | Model | Outputs read from |
|---|---|---|
""" + "\n".join(f"| `{PREFIX}_{v['number']}_{k}.ipynb` | `{v['hf_id']}` | `output/english/three_class/{k}/` |" for k, v in B.MODELS.items()) + """

Each model folder is looked for in this notebook's results folder, in the repository, and (Kaggle) under `/kaggle/input/` — attach the four model notebooks' outputs with `Add Input → Your Work`. Models without results are listed and skipped.

**Baselines.** The group's English baselines are binary only. As a three-class reference, this notebook applies **the same baseline recipe** (`data/english/verify_baseline_split.py`: the same five TF-IDF pipelines, the same text cleaning, hyperparameter chosen on validation, refit on train + validation) to the three labels. It also reports a majority-class reference (always `no`). The original binary baselines are not changed.

**Binary view.** Each three-class model's predictions are also collapsed to `no` vs `hate` and compared with the binary experiments in `output/english/`.
"""

COMP_FIND_CODE = sub(B.COMP_FIND_CODE, 'candidates = [RESULTS_ROOT / key, INPUT_ROOT / "output" / "english" / key]',
                     'candidates = [RESULTS_ROOT / key, INPUT_ROOT / "output" / "english" / "three_class" / key]')
COMP_FIND_CODE = sub(COMP_FIND_CODE, 'KAGGLE_INPUT.glob(f"**/output/english/{key}")', 'KAGGLE_INPUT.glob(f"**/output/english/three_class/{key}")')

COMP_BASE_MD = r"""
## Three-class baselines (the group's recipe, three labels)

For each of the five pipelines: fit on train for every grid value, choose the value with the best **validation** three-class macro-F1 (ties keep the first grid value, as in the original code), refit on train + validation, predict test once. Text cleaning is the baselines' own `baseline_clean_text`.
"""

COMP_BASE_CODE = r"""
import importlib.util
from sklearn.metrics import f1_score

def official_macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0))

def metrics_3(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(mp), "macro_recall": float(mr),
            "macro_f1": float(mf),
            "binary_collapsed_macro_f1": float(f1_score((np.asarray(y_true) > 0).astype(int), (np.asarray(y_pred) > 0).astype(int),
                                                        labels=[0, 1], average="macro", zero_division=0))}

LABEL_IDS = list(ID2LABEL)
_spec = importlib.util.spec_from_file_location("verify_baseline_split", DATA_DIR / "verify_baseline_split.py")
vbs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vbs)          # defines the pipelines and cleaning; does not run the binary baselines
clean = lambda frame: frame[TEXT_COLUMN].map(vbs.prep.baseline_clean_text)
tr_x, va_x, te_x = clean(train_df), clean(val_df), clean(test_df)
trva_x = pd.concat([tr_x, va_x])
tr_y, va_y, te_y = train_df["label_id"], val_df["label_id"], test_df["label_id"]
trva_y = pd.concat([tr_y, va_y])

baseline_rows, baseline_preds = [], {}
for key, (grid, make) in vbs.FACTORIES.items():
    val_scores = [(official_macro_f1(va_y, make(v).fit(tr_x, tr_y).predict(va_x)), v) for v in grid]
    best_val, best = max(val_scores, key=lambda t: t[0])
    pred = make(best).fit(trva_x, trva_y).predict(te_x)
    baseline_preds[key] = pred
    baseline_rows.append({"key": key, "model": vbs.NAMES[key], "selected_hyperparameter": best,
                          "validation_macro_f1": best_val, **{f"test_{k}": v for k, v in metrics_3(te_y, pred).items()}})
majority = np.zeros(len(te_y), dtype=int)   # always "no", the most frequent training label
assert SMOKE_TEST or train_df["label_id"].value_counts().idxmax() == 0   # balanced tiny subset in SMOKE_TEST
baseline_rows.append({"key": "majority_no", "model": "Majority class (always `no`)", "selected_hyperparameter": None,
                      "validation_macro_f1": official_macro_f1(va_y, np.zeros(len(va_y), dtype=int)),
                      **{f"test_{k}": v for k, v in metrics_3(te_y, majority).items()}})
baselines3 = pd.DataFrame(baseline_rows)
baselines3.to_csv(RESULTS_DIR / "metrics" / "baselines_three_class.csv", index=False)
BEST_BASELINE = baselines3[baselines3.key != "majority_no"].sort_values("validation_macro_f1", ascending=False, kind="stable").iloc[0]["key"]
for key, pred in baseline_preds.items():
    out = test_df[["StereoQueerEval_id", "hate_speech"]].copy()
    out["true_id"], out["pred_id"] = te_y.to_numpy(), pred
    out["pred_label"] = out["pred_id"].map(ID2LABEL)
    out["true_bin"], out["pred_bin"] = (out.true_id > 0).astype(int), (out.pred_id > 0).astype(int)
    out.to_csv(RESULTS_DIR / "predictions" / f"baseline3_{key}_test_predictions.tsv", sep="\t", index=False)
print("Best three-class baseline by VALIDATION macro-F1:", BEST_BASELINE)
display(baselines3.round(4))
"""

COMP_TABLE_MD = r"""
## Comparison on the test set (official three-class macro-F1)

**Significance.** For each primary-seed transformer: exact McNemar test against the three-class baseline chosen by validation, and a paired bootstrap (2,000 resamples of the test comments) 95% interval for the difference in three-class macro-F1.
"""

COMP_TABLE_CODE = r"""
from scipy.stats import binomtest

METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "binary_collapsed_macro_f1")
rows = [{"model": f"Baseline (3-class): {r['model']}", "type": "baseline, three-class", "seeds": "-",
         **{m: r[f"test_{m}"] for m in METRICS}} for r in baseline_rows]
per_seed = []
for key in MODEL_DIRS:
    runs = [summary_of(key, f"{key}_seed{s}") for s in SEEDS
            if (MODEL_DIRS[key] / "metrics" / f"{key}_seed{s}_summary.json").exists()]
    for r in runs:
        per_seed.append({"model_key": key, "model": r["model"], "seed": r["seed"], "precision": r.get("precision_used"),
                         "best_epoch": r["best_epoch"], "val_macro_f1": r["validation_metrics"]["macro_f1"],
                         **{f"test_{m}": r["test_metrics"][m] for m in METRICS}})
    primary = next(r for r in runs if r["seed"] == PRIMARY_SEED)
    rows.append({"model": f"{primary['model']}, seed {PRIMARY_SEED}", "type": "transformer, fine-tuned (3-class)",
                 "seeds": str(PRIMARY_SEED), **{m: primary["test_metrics"][m] for m in METRICS}})
    vals = pd.DataFrame([r["test_metrics"] for r in runs])[list(METRICS)]
    rows.append({"model": f"{primary['model']}, mean ± sd over {len(runs)} seeds", "type": "transformer, fine-tuned (3-class)",
                 "seeds": ",".join(str(r["seed"]) for r in runs),
                 **{m: f"{vals[m].mean():.4f} ± {(vals[m].std(ddof=1) if len(runs) > 1 else 0):.4f}" for m in METRICS}})

comparison = pd.DataFrame(rows)
if SMOKE_TEST:
    comparison.insert(0, "WARNING", "SMOKE_TEST_NOT_RESULTS")
comparison.to_csv(RESULTS_DIR / "metrics" / "comparison_test.csv", index=False)
pd.DataFrame(per_seed).to_csv(RESULTS_DIR / "metrics" / "transformers_all_seeds.csv", index=False)
fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else v
lines = ["| Model | Type | Accuracy | Precision (macro) | Recall (macro) | Macro F1 (3-class, official) | Binary-collapsed macro F1 |",
         "|---|---|---:|---:|---:|---:|---:|"]
lines += [f"| {r.model} | {r.type} | {fmt(r.accuracy)} | {fmt(r.macro_precision)} | {fmt(r.macro_recall)} | {fmt(r.macro_f1)} | {fmt(r.binary_collapsed_macro_f1)} |"
          for r in comparison.itertuples()]
if SMOKE_TEST:
    lines[:0] = ["**SMOKE_TEST_NOT_RESULTS: tiny random models on a few rows. Not experiment results.**", ""]
(RESULTS_DIR / "metrics" / "comparison_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
display(comparison)
display(pd.DataFrame(per_seed).round(4))
"""

COMP_SIG_CODE = r"""
def load_pred(path):
    return pd.read_csv(path, sep="\t", dtype={"StereoQueerEval_id": str}).set_index("StereoQueerEval_id")

base = load_pred(RESULTS_DIR / "predictions" / f"baseline3_{BEST_BASELINE}_test_predictions.tsv")
preds = {key: load_pred(MODEL_DIRS[key] / "predictions" / f"{key}_seed{PRIMARY_SEED}_test_predictions.tsv")
         for key in MODEL_DIRS}
test_ids = next(iter(preds.values())).index
base = base.loc[test_ids]
rng = np.random.default_rng(PRIMARY_SEED)
boot_idx = rng.integers(0, len(base), size=(2000, len(base)))
y, pb = base["true_id"].to_numpy(), base["pred_id"].to_numpy()
tests = []
for key, p in preds.items():
    p = p.loc[test_ids]
    assert (p["true_id"].to_numpy() == y).all()
    pt = p["pred_id"].to_numpy()
    t_right, b_right = int(((pt == y) & (pb != y)).sum()), int(((pt != y) & (pb == y)).sum())
    diffs = np.array([official_macro_f1(y[i], pt[i]) - official_macro_f1(y[i], pb[i]) for i in boot_idx])
    tests.append({"model": key, "vs": f"three-class baseline {BEST_BASELINE}",
                  "macro_f1_difference": official_macro_f1(y, pt) - official_macro_f1(y, pb),
                  "bootstrap_95ci_low": float(np.percentile(diffs, 2.5)),
                  "bootstrap_95ci_high": float(np.percentile(diffs, 97.5)),
                  "only_transformer_correct": t_right, "only_baseline_correct": b_right,
                  "mcnemar_exact_p": float(binomtest(t_right, t_right + b_right, 0.5).pvalue) if t_right + b_right else 1.0})
significance = pd.DataFrame(tests)
significance.to_csv(RESULTS_DIR / "metrics" / "significance_vs_best_baseline.csv", index=False)
display(significance.round(4))
"""

COMP_BINARY_MD = r"""
## Binary view: three-class models vs the binary experiments

Each three-class model's test predictions collapsed to `no` vs `hate`, next to the binary-trained model of the same type (seed 42, from `output/english/<model>/`, if present) and the group's best binary baseline (0.7320). This shows whether learning the finer labels costs anything for plain hate detection.
"""

COMP_BINARY_CODE = r"""
binary_rows = []
for key, p in preds.items():
    p = p.loc[test_ids]
    row = {"model": key, "three_class_model_binary_collapsed_macro_f1":
           float(f1_score(p["true_bin"], p["pred_bin"], labels=[0, 1], average="macro", zero_division=0))}
    bsum = BINARY_RESULTS_ROOT / key / "metrics" / f"{key}_seed{PRIMARY_SEED}_summary.json"
    row["binary_trained_model_macro_f1"] = (json.loads(bsum.read_text(encoding="utf-8"))["test_metrics"]["macro_f1"]
                                            if bsum.exists() and not SMOKE_TEST else None)
    binary_rows.append(row)
binary_view = pd.DataFrame(binary_rows)
if BASELINE_METRICS.exists():
    binary_view["best_binary_baseline_macro_f1"] = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))["results"]["logreg_word_char"]["test_macro_f1"]
binary_view.to_csv(RESULTS_DIR / "metrics" / "binary_view.csv", index=False)
display(binary_view.round(4))
"""

COMP_ERR_MD = r"""
## Error analysis

1. Recall of each official label (`no`, `yes_explicit`, `yes_implicit`) for every model, including the best three-class baseline.
2. Where hate comments go wrong: missed entirely (`false_negative`) or put in the other hate class (`explicit_implicit_confusion`).
3. Error rates by the `stereotype` annotation.
4. Overlap of errors between the transformers and the best three-class baseline.
5. `manual_review_misclassified.tsv`: comments misclassified by at least one transformer, with every model's prediction and empty `error_category` / `notes` columns for **manual** coding. Categories are assigned by reading the comments; a wrong prediction may also reflect an ambiguous gold label.
"""

COMP_ERR_CODE = r"""
all_preds = {f"baseline3_{BEST_BASELINE}": base, **{k: p.loc[test_ids] for k, p in preds.items()}}
gold = data.set_index("StereoQueerEval_id").loc[test_ids]

recall = pd.DataFrame({name: (p["pred_id"] == p["true_id"]).groupby(gold["hate_speech"]).mean()
                       for name, p in all_preds.items()})
recall.insert(0, "n", gold["hate_speech"].value_counts())
recall.to_csv(RESULTS_DIR / "error_analysis" / "recall_by_label.csv")
print("Recall of each official label:")
display(recall.round(3))

def error_kind(p):
    t, q = p["true_id"], p["pred_id"]
    return np.select([t == q, (t == 0) & (q > 0), (t > 0) & (q == 0)], ["correct", "false_positive", "false_negative"],
                     "explicit_implicit_confusion")
kinds = pd.DataFrame({name: pd.Series(error_kind(p), index=p.index).value_counts() for name, p in all_preds.items()}).fillna(0).astype(int)
kinds.to_csv(RESULTS_DIR / "error_analysis" / "error_types.csv")
print("Error types (test comments):")
display(kinds)

by_stereo = pd.DataFrame({name: (p["pred_id"] != p["true_id"]).groupby([gold["stereotype"], gold["hate_speech"]]).mean()
                          for name, p in all_preds.items()})
by_stereo.insert(0, "n", gold.groupby(["stereotype", "hate_speech"]).size())
by_stereo.to_csv(RESULTS_DIR / "error_analysis" / "error_rate_by_stereotype_and_label.csv")
print("Error rate by stereotype annotation and original label:")
display(by_stereo.round(3))

wrong = pd.DataFrame({name: p["pred_id"] != p["true_id"] for name, p in all_preds.items()})
overlap = wrong.value_counts().rename("n_comments").reset_index()
overlap.to_csv(RESULTS_DIR / "error_analysis" / "error_overlap.csv", index=False)
keys = list(preds)
print(f"Wrong for all {len(keys)} transformers: {int(wrong[keys].all(axis=1).sum())}; "
      f"and also for the baseline: {int(wrong.all(axis=1).sum())}")

review = gold[["yt_title", "yt_comment", "hate_speech", "stereotype", "target"]].copy()
for name, p in all_preds.items():
    review[f"{name}_pred"] = p["pred_label"]
review["n_transformers_wrong"] = wrong[keys].sum(axis=1)
review["baseline_wrong"] = wrong[f"baseline3_{BEST_BASELINE}"]
review = review[review["n_transformers_wrong"] > 0].copy()
review["error_category"] = ""
review["notes"] = ""
review = review.sort_values(["n_transformers_wrong", "hate_speech"], ascending=[False, True])
review.to_csv(RESULTS_DIR / "error_analysis" / "manual_review_misclassified.tsv", sep="\t")
print(f"{len(review)} comments misclassified by at least one transformer.")
"""


def comparison_notebook():
    vals = {"KIND": "comparison"}
    setup = sub(SETUP_CODE, 'NOTEBOOK_KIND = "__KIND__"', 'NOTEBOOK_KIND = "comparison"')
    export_md = sub(fill(EXPORT_MD, **vals), "Model weights (`CHECKPOINT_DIR/comparison_seed42/best_model/`) are not committed to Git.\n\n", "")
    return [
        md(COMP_INTRO), md(SETUP_MD), code(setup),
        md("## Data"), code(DATA_CODE),
        md("## Model results found"), code(COMP_FIND_CODE.replace("__MODEL_KEYS__", repr(B.ORDER))),
        md(COMP_BASE_MD), code(COMP_BASE_CODE),
        md(COMP_TABLE_MD), code(COMP_TABLE_CODE), code(COMP_SIG_CODE),
        md(COMP_BINARY_MD), code(COMP_BINARY_CODE),
        md(COMP_ERR_MD), code(COMP_ERR_CODE),
        md(export_md), code(EXPORT_CODE),
    ]


def main():
    out = []
    for key in B.ORDER:
        out.append(write(model_notebook(key), f"{PREFIX}_{B.MODELS[key]['number']}_{key}.ipynb", gpu=True))
    out.append(write(comparison_notebook(), f"{PREFIX}_05_comparison_error_analysis.ipynb", gpu=False))
    for p in out:
        print(p.name)


if __name__ == "__main__":
    sys.exit(main())
