import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

E5_MODEL = "intfloat/multilingual-e5-large"
FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
PARSBERT_OOF_FILE = "results/fa_parsbert_oof_predictions.tsv"
XLMR_OOF_FILE = "results/fa_xlmr_oof_predictions.tsv"

LABELS = ["no", "yes_explicit", "yes_implicit"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
SEED = 42


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def encode_e5(texts, model_name=E5_MODEL, batch_size=16):
    device = get_device()
    print(f"Encoding {len(texts)} texts with {model_name} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embs = []
    prefixed = [f"query: {t}" for t in texts]
    with torch.no_grad():
        for i in range(0, len(prefixed), batch_size):
            batch = prefixed[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            summed = torch.sum(out.last_hidden_state * mask, 1)
            counts = torch.clamp(mask.sum(1), min=1e-9)
            emb = summed / counts
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs)


def run_stack():
    t0 = time.time()
    df = pd.read_csv(FA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " | " + comment).str.strip()
    y = df["hate_speech"].astype(str).str.strip().map(LABEL2ID).values

    # 1. Extract frozen multilingual-e5-large embeddings once (fast!)
    X_e5 = encode_e5(text.tolist())
    print(f"E5 embeddings shape: {X_e5.shape} (done in {time.time()-t0:.1f}s)", flush=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    e5_lr_probs = np.zeros((len(df), 3), dtype=float)
    e5_mlp_probs = np.zeros((len(df), 3), dtype=float)
    tfidf_probs = np.zeros((len(df), 3), dtype=float)

    for train_idx, val_idx in cv.split(text, y):
        # E5 + Logistic Regression
        lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        lr.fit(X_e5[train_idx], y[train_idx])
        e5_lr_probs[val_idx] = lr.predict_proba(X_e5[val_idx])

        # E5 + Regularized MLP
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_e5[train_idx])
        X_va_s = scaler.transform(X_e5[val_idx])
        mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=2.0, max_iter=500, random_state=SEED)
        mlp.fit(X_tr_s, y[train_idx])
        e5_mlp_probs[val_idx] = mlp.predict_proba(X_va_s)

        # Word + Char TF-IDF LogisticRegression
        feats = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)),
        ])
        pipe = Pipeline([
            ("feats", feats),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)),
        ])
        pipe.fit(text.iloc[train_idx], y[train_idx])
        tfidf_probs[val_idx] = pipe.predict_proba(text.iloc[val_idx])

    pb_df = pd.read_csv(PARSBERT_OOF_FILE, sep="\t", encoding="utf-8")
    pb_probs = pb_df[["prob_no", "prob_yes_explicit", "prob_yes_implicit"]].values

    xlmr_df = pd.read_csv(XLMR_OOF_FILE, sep="\t", encoding="utf-8")
    xlmr_probs = xlmr_df[["prob_no", "prob_yes_explicit", "prob_yes_implicit"]].values

    models = {
        "E5-Large + LogReg": e5_lr_probs,
        "E5-Large + MLP": e5_mlp_probs,
        "TF-IDF + LogReg": tfidf_probs,
        "ParsBERT v1": pb_probs,
        "XLM-R Fast": xlmr_probs,
    }

    print("\n--- Individual Model 5-Fold OOF Macro-F1 ---")
    for name, probs in models.items():
        score = f1_score(y, np.argmax(probs, axis=1), average="macro")
        print(f"  {name:20s}: {score:.4f}")

    # Clean probability ensembles (no overfitting multipliers)
    ensembles = {
        "E5_LR + ParsBERT (50/50)": 0.50 * e5_lr_probs + 0.50 * pb_probs,
        "E5_LR + TFIDF + ParsBERT": 0.40 * e5_lr_probs + 0.30 * tfidf_probs + 0.30 * pb_probs,
        "E5_MLP + TFIDF + ParsBERT": 0.40 * e5_mlp_probs + 0.30 * tfidf_probs + 0.30 * pb_probs,
        "All-4 Equal Blend": 0.25 * e5_lr_probs + 0.25 * e5_mlp_probs + 0.25 * tfidf_probs + 0.25 * pb_probs,
        "All-5 Equal Blend": 0.20 * (e5_lr_probs + e5_mlp_probs + tfidf_probs + pb_probs + xlmr_probs),
    }

    print("\n--- Clean Ensemble 5-Fold OOF Macro-F1 ---")
    best_name = None
    best_f1 = -1.0
    best_probs = None
    for name, probs in ensembles.items():
        score = f1_score(y, np.argmax(probs, axis=1), average="macro")
        print(f"  {name:28s}: {score:.4f}")
        if score > best_f1:
            best_f1 = score
            best_name = name
            best_probs = probs

    # Check if E5 alone beats ensembles
    for name, probs in models.items():
        score = f1_score(y, np.argmax(probs, axis=1), average="macro")
        if score > best_f1:
            best_f1 = score
            best_name = name
            best_probs = probs

    best_preds = np.argmax(best_probs, axis=1)
    print("\n==========================================")
    print(f"WINNING SETUP: {best_name} | OOF Macro-F1: {best_f1:.4f}")
    print("==========================================")
    print(classification_report(y, best_preds, target_names=LABELS, digits=4))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y, best_preds), index=LABELS, columns=LABELS))

    out_df = df[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech"]].copy()
    out_df["best_pred_label"] = [LABELS[i] for i in best_preds]
    out_df["prob_no"] = best_probs[:, 0]
    out_df["prob_yes_explicit"] = best_probs[:, 1]
    out_df["prob_yes_implicit"] = best_probs[:, 2]
    out_df.to_csv("results/fa_e5_stack_oof_predictions.tsv", sep="\t", index=False)
    print("Saved best OOF predictions to results/fa_e5_stack_oof_predictions.tsv")


if __name__ == "__main__":
    run_stack()
