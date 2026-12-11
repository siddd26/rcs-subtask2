# Persian (FA) Subtask B — Hate Speech Classification Summary

## Dataset & Key EDA Takeaways
- **Persian (FA) Dev Set:** 100 rows total — 53 `no` (53.0%), 30 `yes_explicit` (30.0%), and 17 `yes_implicit` (17.0%).
- **Cross-Lingual Source Data:** EN (2,989), IT (2,400), and NL (2,238) provide balanced `yes_implicit` (~21.8%–25.8%) and `yes_explicit` (~27.1%–27.9%) supervision.
- **Length & Truncation:** Mean comment length in FA is 24.1 words (P95: 70 words), while mean description length is 119.6 words—placing `Comment` before `Description` prevents truncating the comment at `max_length=128`.
- **Stereotype & Error Patterns:** 50.0% (15/30) of `yes_explicit` and 23.5% (4/17) of `yes_implicit` in FA overlap with `stereotype=yes`; primary error mode is `yes_implicit` misclassified as `no` (11/17) due to coded/non-slur phrasing.

## Best Model & 5-Fold CV Results (FA)
- **Architecture:** Frozen `intfloat/multilingual-e5-large` (`passage: ` prefix + Persian Unicode normalization) + `LogisticRegression` (`C=2.0`, `class_weight="balanced"`, `fa_weight=3.0`, `yes_implicit_prob_multiplier=0.8`).
- **5-Fold CV Macro-F1:** `0.5815` (raw argmax) -> **`0.5970`** (nested threshold tuning).

## Key Artifacts
- `src/eda_subtask_b.py` & `results/subtask_b_eda_and_error_analysis.md`: Cross-lingual EDA, confusion matrix, and per-class F1 analysis.
- `src/predict_subtask_b_test.py`: End-to-end test inference and Codabench TSV submission generator.
- `models/persian_subtask_b_e5_logreg.joblib` & `models/persian_subtask_b_config.json`: Exported model and calibrated threshold config.
