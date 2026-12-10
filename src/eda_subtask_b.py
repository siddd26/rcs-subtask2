import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA_FILES = {
    "EN": "StereoQueerEval_training/StereoQueerEval_EN_training.tsv",
    "IT": "StereoQueerEval_training/StereoQueerEval_IT_training.tsv",
    "NL": "StereoQueerEval_training/StereoQueerEval_NL_training.tsv",
    "FA": "StereoQueerEval_training/StereoQueerEval_FA_development.tsv",
}
CLASSES = ["no", "yes_implicit", "yes_explicit"]


def main():
    os.makedirs("results", exist_ok=True)
    lines = ["# Subtask B (Hate Speech Classification) — Cross-Lingual EDA & Error Analysis\n"]

    # 1. Class distribution across all 4 languages
    lines.append("## 1. Class Distribution Across Languages\n")
    lines.append("| Language | Split | Total | `no` | `yes_implicit` | `yes_explicit` | Implicit % |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    dfs = {}
    for lang, path in DATA_FILES.items():
        df = pd.read_csv(path, sep="\t")
        dfs[lang] = df
        vc = df["hate_speech"].value_counts()
        n_total = len(df)
        n_no = int(vc.get("no", 0))
        n_imp = int(vc.get("yes_implicit", 0))
        n_exp = int(vc.get("yes_explicit", 0))
        split = "dev" if lang == "FA" else "train"
        lines.append(
            f"| **{lang}** | {split} | {n_total} | {n_no} ({n_no/n_total:.1%}) | "
            f"{n_imp} ({n_imp/n_total:.1%}) | {n_exp} ({n_exp/n_total:.1%}) | {n_imp/n_total:.1%} |"
        )

    # 2. Text length & missing field diagnostics
    lines.append("\n## 2. Field Completeness & Character/Word Lengths\n")
    lines.append("| Language | Missing Desc | Dup Comments | Mean Title Words | Mean Desc Words | Mean Comment Words | P95 Comment Words |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for lang, df in dfs.items():
        miss_desc = int(df["yt_description"].isna().sum())
        dup_comm = int(df["yt_comment"].duplicated().sum())
        t_len = df["yt_title"].fillna("").str.split().str.len().mean()
        d_len = df["yt_description"].fillna("").str.split().str.len().mean()
        c_words = df["yt_comment"].fillna("").str.split().str.len()
        lines.append(
            f"| **{lang}** | {miss_desc} | {dup_comm} | {t_len:.1f} | {d_len:.1f} | {c_words.mean():.1f} | {np.percentile(c_words, 95):.0f} |"
        )

    # 3. Subtask A (Stereotype) vs Subtask B (Hate Speech) Overlap
    lines.append("\n## 3. Subtask A (`stereotype`) vs. Subtask B (`hate_speech`) Overlap\n")
    for lang in ["FA", "EN"]:
        df = dfs[lang]
        ct = pd.crosstab(df["hate_speech"], df["stereotype"])
        lines.append(f"### {lang}\n")
        lines.append("| `hate_speech` \\ `stereotype` | `no` | `yes` |")
        lines.append("|---|---:|---:|")
        for cls in CLASSES:
            r_no = int(ct.loc[cls, "no"]) if cls in ct.index and "no" in ct.columns else 0
            r_yes = int(ct.loc[cls, "yes"]) if cls in ct.index and "yes" in ct.columns else 0
            lines.append(f"| `{cls}` | {r_no} | {r_yes} |")
        lines.append("")

    # 4. Persian (FA) Model OOF Error Analysis
    oof_path = "results/fa_e5_tuned_oof_predictions.tsv"
    if os.path.exists(oof_path):
        oof = pd.read_csv(oof_path, sep="\t")
        pred_col = [c for c in oof.columns if "pred" in c][0]
        gold_col = [c for c in oof.columns if c in ["hate_speech", "gold", "label", "true"] or "gold" in c][0]
        y_true = oof[gold_col].astype(str)
        y_pred = oof[pred_col].astype(str)

        macro = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
        lines.append(f"## 4. Persian (`FA`) 5-Fold OOF Error Analysis (Macro-F1 = **{macro:.4f}**)\n")
        lines.append("### Confusion Matrix (Rows = Gold, Cols = Predicted)\n")
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
        lines.append("| Gold \\ Pred | `no` | `yes_implicit` | `yes_explicit` |")
        lines.append("|---|---:|---:|---:|")
        for idx, cls in enumerate(CLASSES):
            lines.append(f"| `{cls}` | {cm[idx,0]} | {cm[idx,1]} | {cm[idx,2]} |")

        rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
        lines.append("\n### Per-Class Precision / Recall / F1\n")
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("|---|---:|---:|---:|---:|")
        for cls in CLASSES:
            r = rep[cls]
            lines.append(f"| `{cls}` | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1-score']:.4f} | {int(r['support'])} |")

        errors = oof[y_true != y_pred]
        lines.append(f"\n### Sample Misclassified Persian Comments ({len(errors)}/{len(oof)} errors)\n")
        for _, row in errors.head(12).iterrows():
            txt = str(row.get("yt_comment", "")).replace("\n", " ")[:180]
            lines.append(f"- **{row['StereoQueerEval_id']}**: Gold `{row[gold_col]}` → Pred `{row[pred_col]}` — {txt}")

    out_md = "\n".join(lines) + "\n"
    with open("results/subtask_b_eda_and_error_analysis.md", "w") as f:
        f.write(out_md)
    print(out_md)


if __name__ == "__main__":
    main()
