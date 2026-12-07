"""Extract the English Subtask B data and reproduce the English baselines' split.

Run from the repository root:

    python data/english/prepare_english_subtask2.py

Reads (never modifies) StereoQueerEval_training/StereoQueerEval_EN_training.tsv and writes:

- data/english/english_subtask2.tsv           original columns, text unchanged,
                                              plus hate_speech_bin and split
- data/english/english_split_assignments.tsv  StereoQueerEval_id -> split
- data/english/dataset_summary.json           counts used in DATASET_SUMMARY.md

The split repeats notebooks/ENG/02_TaskB_Preprocessing.ipynb exactly: same row
filtering, same cleaned text, binary labels, stratified 60/20/20 with
random_state=42. The cleaned text is used only to decide which rows the baseline
kept and to reproduce its split; it is not saved and not used as model input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
# The repository's own English cleaner (documented there as matching notebook 02's clean_text()).
from model_manager import HateSpeechModelManager  # noqa: E402

SOURCE = ROOT / "StereoQueerEval_training" / "StereoQueerEval_EN_training.tsv"
OUT_DIR = ROOT / "data" / "english"
SEED = 42
ORIGINAL_COLUMNS = [
    "StereoQueerEval_id", "yt_title", "yt_description", "yt_comment",
    "stereotype", "hate_speech", "target",
]
BINARY_MAP = {"no": 0, "yes_implicit": 1, "yes_explicit": 1}


def baseline_clean_text(text):
    """Baseline cleaning: notebook 02's clean_text(), via model_manager's implementation."""
    if pd.isna(text):  # notebook 02 maps missing text to ""
        return ""
    return HateSpeechModelManager._clean_english(str(text))


def reproduce_baseline_split() -> pd.DataFrame:
    """Return StereoQueerEval_id/split exactly as the baseline notebook assigns them."""
    raw_df = pd.read_csv(SOURCE, sep="\t", dtype=str)
    df = raw_df.drop_duplicates().dropna(subset=["yt_comment", "hate_speech"]).copy()
    df["hate_speech"] = df["hate_speech"].str.strip().str.lower()
    df["clean_text"] = df["yt_comment"].map(baseline_clean_text)
    df = df[df["clean_text"].ne("")].copy()
    df["hate_speech_bin"] = df["hate_speech"].map(BINARY_MAP).astype(int)

    X, y = df["clean_text"], df["hate_speech_bin"]
    X_train, X_rem, _, y_rem = train_test_split(
        X, y, test_size=0.40, random_state=SEED, stratify=y
    )
    X_val, X_test, _, _ = train_test_split(
        X_rem, y_rem, test_size=0.50, random_state=SEED, stratify=y_rem
    )
    parts = []
    for name, part in (("train", X_train), ("validation", X_val), ("test", X_test)):
        parts.append(pd.DataFrame({
            "StereoQueerEval_id": df.loc[part.index, "StereoQueerEval_id"].values,
            "split": name,
            # Order within each split as produced by train_test_split (the baseline's row order).
            "split_order": range(len(part)),
        }))
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    # keep_default_na=False keeps every field exactly as written (e.g. a comment "NA").
    original = pd.read_csv(SOURCE, sep="\t", dtype=str, keep_default_na=False)
    assert list(original.columns) == ORIGINAL_COLUMNS, original.columns.tolist()

    ids = original["StereoQueerEval_id"]
    non_english = ids[~ids.str.startswith("training_EN_")]
    assert non_english.empty, f"Non-English IDs found: {non_english.tolist()[:5]}"
    assert ids.is_unique, "Duplicate StereoQueerEval_id values"
    unknown = set(original["hate_speech"]) - set(BINARY_MAP)
    assert not unknown, f"Unexpected hate_speech labels: {unknown}"

    assignments = reproduce_baseline_split()
    excluded = sorted(set(ids) - set(assignments["StereoQueerEval_id"]))

    english = original.merge(
        assignments, on="StereoQueerEval_id", how="left", validate="one_to_one"
    )
    english["hate_speech_bin"] = english["hate_speech"].map(BINARY_MAP).astype(int)
    english["split"] = english["split"].fillna("excluded")
    english = english.drop(columns="split_order")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    english.to_csv(OUT_DIR / "english_subtask2.tsv", sep="\t", index=False)
    assignments.to_csv(OUT_DIR / "english_split_assignments.tsv", sep="\t", index=False)

    # Round-trip check: the saved file reproduces the original fields byte-for-byte.
    reloaded = pd.read_csv(OUT_DIR / "english_subtask2.tsv", sep="\t", dtype=str,
                           keep_default_na=False)
    pd.testing.assert_frame_equal(reloaded[ORIGINAL_COLUMNS], original)

    def counts(frame, column):
        c = frame[column].value_counts()
        return {str(k): {"count": int(v), "percent": round(100 * v / len(frame), 2)}
                for k, v in c.items()}

    comment = original["yt_comment"]
    words = comment.str.split().str.len()
    summary = {
        "source_file": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "total_rows": len(original),
        "columns": ORIGINAL_COLUMNS,
        "unique_ids": int(ids.nunique()),
        "unique_comments": int(comment.nunique()),
        "duplicate_full_rows": int(original.duplicated().sum()),
        "empty_or_whitespace_comments": int(comment.str.strip().eq("").sum()),
        "empty_fields_per_column": {c: int(original[c].str.strip().eq("").sum())
                                    for c in ORIGINAL_COLUMNS},
        "non_english_ids": len(non_english),
        "rows_excluded_by_baseline_filtering": excluded,
        "hate_speech_counts": counts(original, "hate_speech"),
        "binary_counts": counts(english.assign(b=english["hate_speech_bin"].map(
            {0: "not_hate", 1: "hate"})), "b"),
        "comment_words": {q: float(words.quantile(p)) for q, p in
                          [("min", 0), ("median", .5), ("p90", .9), ("p95", .95),
                           ("p99", .99), ("max", 1)]},
        "splits": {
            name: {
                "rows": int(len(part)),
                "binary": {str(k): int(v) for k, v in
                           part["hate_speech_bin"].value_counts().sort_index().items()},
                "three_class": {str(k): int(v) for k, v in
                                part["hate_speech"].value_counts().sort_index().items()},
            }
            for name, part in english.groupby("split")
        },
        "split_method": "baseline notebook 02: stratified (binary) 60/20/20, random_state=42",
    }
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
