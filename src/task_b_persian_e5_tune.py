import os
import re
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

E5_MODEL = "intfloat/multilingual-e5-large"
FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
PARSBERT_OOF_FILE = "results/fa_parsbert_oof_predictions.tsv"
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


def encode_e5(texts, batch_size=16):
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    model = AutoModel.from_pretrained(E5_MODEL).to(device)
    model.eval()

    embs = []
    prefixed = [f"query: {t}" for t in texts]
    with torch.no_grad():
        for i in range(0, len(prefixed), batch_size):
            batch = prefixed[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embs.append(pooled.cpu().numpy())
    return np.vstack(embs)


def upsample_minority(X_tr, y_tr, seed=42):
    rng = np.random.default_rng(seed)
    X_parts = [X_tr]
    y_parts = [y_tr]
    max_cnt = max(np.sum(y_tr == c) for c in [0, 1, 2])
    for c in [1, 2]:
        idx = np.where(y_tr == c)[0]
        needed = max_cnt - len(idx)
        if needed > 0:
            chosen = rng.choice(idx, size=needed, replace=True)
            X_parts.append(X_tr[chosen])
            y_parts.append(y_tr[chosen])
    return np.vstack(X_parts), np.concatenate(y_parts)


def eval_oof(model_fn, X, y, cv, balance_upsample=False, fold_offset=0):
    oof_probs = np.zeros((len(y), 3), dtype=float)
    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), 1):
        X_tr_raw, y_tr_raw = X[tr_idx], y[tr_idx]
        if balance_upsample:
            X_tr_raw, y_tr_raw = upsample_minority(X_tr_raw, y_tr_raw, seed=SEED + fold_offset + fold)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw)
        X_va = scaler.transform(X[va_idx])
        clf = model_fn()
        clf.fit(X_tr, y_tr_raw)
        oof_probs[va_idx] = clf.predict_proba(X_va)
    preds = np.argmax(oof_probs, axis=1)
    return f1_score(y, preds, average="macro"), preds, oof_probs


def run_tune():
    df = pd.read_csv(FA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " | " + comment).str.strip()
    y = df["hate_speech"].astype(str).str.strip().map(LABEL2ID).values

    X = encode_e5(text.tolist())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    configs = [
        ("MLP(64) alpha=5", lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=5.0, max_iter=600, random_state=SEED), False),
        ("MLP(128) alpha=5", lambda: MLPClassifier(hidden_layer_sizes=(128,), alpha=5.0, max_iter=600, random_state=SEED), False),
        ("MLP(128,64) alpha=5", lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=5.0, max_iter=600, random_state=SEED), False),
        ("MLP(128,64) alpha=10", lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=10.0, max_iter=600, random_state=SEED), False),
        ("MLP(64) alpha=10 + upsamp", lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=10.0, max_iter=600, random_state=SEED), True),
        ("MLP(128,64) alpha=10 + upsamp", lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=10.0, max_iter=600, random_state=SEED), True),
        ("LogReg C=0.5 bal", lambda: LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED), False),
        ("LogReg C=5.0 bal", lambda: LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=SEED), False),
    ]

    best_f1 = -1.0
    best_name = ""
    best_preds = None
    best_probs = None

    print("\n--- E5-Large Classifier Sweep (5-Fold OOF Macro-F1) ---", flush=True)
    for idx, (name, fn, up_flag) in enumerate(configs):
        score, preds, probs = eval_oof(fn, X, y, cv, balance_upsample=up_flag, fold_offset=idx * 10)
        print(f"  {name:28s}: {score:.4f}", flush=True)
        if score > best_f1:
            best_f1 = score
            best_name = name
            best_preds = preds
            best_probs = probs

    # Also check blending top E5 probs with ParsBERT v1 OOF if present
    if os.path.exists(PARSBERT_OOF_FILE):
        pb_df = pd.read_csv(PARSBERT_OOF_FILE, sep="\t", encoding="utf-8")
        pb_probs = pb_df[["prob_no", "prob_yes_explicit", "prob_yes_implicit"]].values
        for alpha_pb in [0.15, 0.25, 0.35]:
            blend_probs = (1.0 - alpha_pb) * best_probs + alpha_pb * pb_probs
            blend_preds = np.argmax(blend_probs, axis=1)
            blend_f1 = f1_score(y, blend_preds, average="macro")
            b_name = f"{best_name} + ParsBERT({alpha_pb:.2f})"
            print(f"  {b_name:28s}: {blend_f1:.4f}", flush=True)
            if blend_f1 > best_f1:
                best_f1 = blend_f1
                best_name = b_name
                best_preds = blend_preds
                best_probs = blend_probs

    print("\n==========================================", flush=True)
    print(f"BEST E5 CONFIG: {best_name} | OOF Macro-F1: {best_f1:.4f}", flush=True)
    print("==========================================", flush=True)
    print(classification_report(y, best_preds, target_names=LABELS, digits=4), flush=True)
    print("Confusion Matrix (rows=true, cols=pred):", flush=True)
    print(pd.DataFrame(confusion_matrix(y, best_preds), index=LABELS, columns=LABELS), flush=True)

    out_df = df[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech"]].copy()
    out_df["best_pred_label"] = [LABELS[i] for i in best_preds]
    out_df["prob_no"] = best_probs[:, 0]
    out_df["prob_yes_explicit"] = best_probs[:, 1]
    out_df["prob_yes_implicit"] = best_probs[:, 2]
    out_df.to_csv("results/fa_e5_tuned_oof_predictions.tsv", sep="\t", index=False)
    print("Saved tuned E5 OOF predictions to results/fa_e5_tuned_oof_predictions.tsv", flush=True)


if __name__ == "__main__":
    run_tune()
