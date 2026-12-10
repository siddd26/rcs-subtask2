import re
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

DATA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return text.strip()


def run_word_char_experiment():
    df = pd.read_csv(DATA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " " + comment).str.strip()
    y = df["hate_speech"].astype(str).str.strip()

    models = {
        "LogReg Word+Char (balanced, C=1.0)": LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
        "LinearSVC Word+Char (balanced, C=0.5)": LinearSVC(C=0.5, class_weight="balanced", max_iter=2000),
        "LinearSVC Word+Char (balanced, C=1.0)": LinearSVC(C=1.0, class_weight="balanced", max_iter=2000),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_f1 = -1.0
    best_name = ""
    best_preds = None

    for name, clf in models.items():
        oof_preds = np.empty(len(df), dtype=object)
        for train_idx, val_idx in cv.split(text, y):
            features = FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)),
            ])
            pipe = Pipeline([
                ("features", features),
                ("clf", clf),
            ])
            pipe.fit(text.iloc[train_idx], y.iloc[train_idx])
            oof_preds[val_idx] = pipe.predict(text.iloc[val_idx])

        macro_f1 = f1_score(y, oof_preds, average="macro")
        print(f"=== {name} | OOF Macro-F1: {macro_f1:.4f} ===")
        print(classification_report(y, oof_preds, digits=4))

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_preds = oof_preds.copy()

    print(f"\nBest Word+Char Model: {best_name} (Macro-F1: {best_f1:.4f})")
    labels = ["no", "yes_explicit", "yes_implicit"]
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y, best_preds, labels=labels), index=labels, columns=labels))

    df_err = df[y != best_preds].copy()
    df_err["predicted_hate_speech"] = best_preds[y != best_preds]
    df_err[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech", "predicted_hate_speech"]].to_csv(
        "results/fa_error_analysis.tsv", sep="\t", index=False
    )
    print(f"Saved {len(df_err)} misclassified rows to results/fa_error_analysis.tsv")


if __name__ == "__main__":
    run_word_char_experiment()
