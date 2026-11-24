import re
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

DATA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return text.strip()


def run_baseline():
    df = pd.read_csv(DATA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " " + comment).str.strip()
    y = df["hate_speech"].astype(str).str.strip()

    print(f"File: {DATA_FILE} | Rows: {len(df)}")
    print("Hate speech label counts:\n", y.value_counts(), "\n")

    models = {
        "LogReg (balanced, C=1.0)": LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
        "LinearSVC (balanced, C=0.1)": LinearSVC(C=0.1, class_weight="balanced", max_iter=2000),
        "LinearSVC (balanced, C=1.0)": LinearSVC(C=1.0, class_weight="balanced", max_iter=2000),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        oof_preds = np.empty(len(df), dtype=object)
        for train_idx, val_idx in cv.split(text, y):
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
                ("clf", clf),
            ])
            pipe.fit(text.iloc[train_idx], y.iloc[train_idx])
            oof_preds[val_idx] = pipe.predict(text.iloc[val_idx])

        macro_f1 = f1_score(y, oof_preds, average="macro")
        print(f"=== {name} | OOF Macro-F1: {macro_f1:.4f} ===")
        print(classification_report(y, oof_preds, digits=4))


if __name__ == "__main__":
    run_baseline()
