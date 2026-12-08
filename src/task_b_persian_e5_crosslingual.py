from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer
from src.export_persian_model import normalize_persian

LABELS = ["no", "yes_explicit", "yes_implicit"]
L2I = {k: i for i, k in enumerate(LABELS)}
MODEL = "intfloat/multilingual-e5-large"
DATA_DIR = Path("StereoQueerEval_training")
AUX_FILES = [
    "StereoQueerEval_EN_training.tsv",
    "StereoQueerEval_IT_training.tsv",
    "StereoQueerEval_NL_training.tsv",
]


def load_split(path: Path, is_fa: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", encoding="utf-8")
    texts = df["yt_comment"].fillna("").astype(str)
    if is_fa:
        texts = texts.map(normalize_persian)
    out = pd.DataFrame({
        "text": "passage: " + texts.str.strip(),
        "y": df["hate_speech"].astype(str).str.strip().map(L2I),
    })
    return out.dropna(subset=["y"]).assign(y=lambda d: d["y"].astype(int))


@torch.no_grad()
def encode(texts: list[str], tok, model, device: str, batch_size: int = 64) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vecs.append(pooled.cpu().numpy())
    return np.vstack(vecs)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {MODEL} on {device} (local cache)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).to(device)
    model.eval()

    fa = load_split(DATA_DIR / "StereoQueerEval_FA_development.tsv", is_fa=True)
    aux = pd.concat([load_split(DATA_DIR / f) for f in AUX_FILES], ignore_index=True)

    X_fa = encode(fa["text"].tolist(), tok, model, device)
    y_fa = fa["y"].to_numpy()
    X_aux = encode(aux["text"].tolist(), tok, model, device)
    y_aux = aux["y"].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fa_weight in [1.0, 5.0, 10.0]:
        oof = np.zeros(len(fa), dtype=int)
        for tr_idx, va_idx in skf.split(X_fa, y_fa):
            X_tr = np.vstack([X_aux, X_fa[tr_idx]])
            y_tr = np.concatenate([y_aux, y_fa[tr_idx]])
            w_tr = np.concatenate([np.ones(len(y_aux)), np.full(len(tr_idx), fa_weight)])

            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            oof[va_idx] = clf.predict(X_fa[va_idx])

        f1 = f1_score(y_fa, oof, average="macro")
        print(f"E5-Large (EN+IT+NL + FA*w={fa_weight}) 5-fold FA Macro-F1: {f1:.4f}", flush=True)
        if fa_weight == 5.0:
            print(classification_report(y_fa, oof, target_names=LABELS, digits=4), flush=True)


if __name__ == "__main__":
    main()
