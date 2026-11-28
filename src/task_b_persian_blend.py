import re
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

warnings.filterwarnings("ignore")

FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
XLMR_OOF_FILE = "results/fa_xlmr_oof_predictions.tsv"
LABELS = ["no", "yes_explicit", "yes_implicit"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
SEED = 42


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def apply_multipliers(probs: np.ndarray, mults: np.ndarray) -> np.ndarray:
    return np.argmax(probs * mults[None, :], axis=1)


def find_best_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    best_mults = np.ones(3, dtype=float)
    best_f1 = f1_score(y_true, np.argmax(probs, axis=1), average="macro")

    # Random + local search over class multipliers
    candidates = [np.ones(3)]
    for _ in range(1500):
        m = np.array([
            rng.uniform(0.5, 1.5),
            rng.uniform(0.7, 2.5),
            rng.uniform(0.8, 3.0),
        ])
        candidates.append(m)

    for m in candidates:
        preds = apply_multipliers(probs, m)
        score = f1_score(y_true, preds, average="macro")
        if score > best_f1:
            best_f1 = score
            best_mults = m

    return best_mults


def run_blend():
    df = pd.read_csv(FA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " | " + comment).str.strip()
    y_true = df["hate_speech"].astype(str).str.strip().map(LABEL2ID).values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tfidf_oof_probs = np.zeros((len(df), 3), dtype=float)

    for train_idx, val_idx in cv.split(text, y_true):
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)),
        ])
        pipe = Pipeline([
            ("features", features),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)),
        ])
        pipe.fit(text.iloc[train_idx], y_true[train_idx])
        raw_probs = pipe.predict_proba(text.iloc[val_idx])

        # Align columns safely to LABELS order
        aligned = np.zeros((len(val_idx), 3), dtype=float)
        for cls_id in pipe.classes_:
            col_pos = list(pipe.classes_).index(cls_id)
            aligned[:, int(cls_id)] = raw_probs[:, col_pos]
        tfidf_oof_probs[val_idx] = aligned

    tfidf_raw_f1 = f1_score(y_true, np.argmax(tfidf_oof_probs, axis=1), average="macro")
    print(f"TF-IDF LogReg OOF Macro-F1 (raw argmax): {tfidf_raw_f1:.4f}")

    xlmr_df = pd.read_csv(XLMR_OOF_FILE, sep="\t", encoding="utf-8")
    xlmr_probs = xlmr_df[["prob_no", "prob_yes_explicit", "prob_yes_implicit"]].values
    xlmr_raw_f1 = f1_score(y_true, np.argmax(xlmr_probs, axis=1), average="macro")
    print(f"XLM-R OOF Macro-F1 (raw argmax):       {xlmr_raw_f1:.4f}")

    best_overall_f1 = -1.0
    best_summary = ""
    best_preds = None

    for w_tfidf in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
        blend_probs = w_tfidf * tfidf_oof_probs + (1.0 - w_tfidf) * xlmr_probs

        # Nested CV for multiplier tuning (no leakage)
        nested_preds = np.zeros(len(df), dtype=int)
        fold_mults = []
        for tr_idx, va_idx in cv.split(blend_probs, y_true):
            m = find_best_multipliers(blend_probs[tr_idx], y_true[tr_idx])
            fold_mults.append(m)
            nested_preds[va_idx] = apply_multipliers(blend_probs[va_idx], m)

        nested_f1 = f1_score(y_true, nested_preds, average="macro")
        avg_m = np.mean(fold_mults, axis=0)
        print(
            f"Weight TF-IDF={w_tfidf:.2f}, XLM-R={1-w_tfidf:.2f} | "
            f"Nested OOF Macro-F1: {nested_f1:.4f} | Avg mults: {np.round(avg_m, 2)}"
        )

        if nested_f1 > best_overall_f1:
            best_overall_f1 = nested_f1
            best_summary = f"w_tfidf={w_tfidf:.2f}, w_xlmr={1-w_tfidf:.2f}, avg_mults={np.round(avg_m, 2)}"
            best_preds = nested_preds.copy()

    print("\n==========================================")
    print(f"Best Nested OOF Macro-F1: {best_overall_f1:.4f} ({best_summary})")
    print("==========================================")
    print(classification_report(y_true, best_preds, target_names=LABELS, digits=4))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y_true, best_preds), index=LABELS, columns=LABELS))

    out_df = df[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech"]].copy()
    out_df["blend_pred_label"] = [LABELS[i] for i in best_preds]
    out_df.to_csv("results/fa_blend_oof_predictions.tsv", sep="\t", index=False)
    print("Saved blended OOF predictions to results/fa_blend_oof_predictions.tsv")


if __name__ == "__main__":
    run_blend()
