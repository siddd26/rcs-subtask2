import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

E5_MODEL = "intfloat/multilingual-e5-large"
FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
OUT_PATH = "models/farsi/farsi_e5_logreg.joblib"
LABELS = {0: "no", 1: "yes_explicit", 2: "yes_implicit"}
LABEL2ID = {v: k for k, v in LABELS.items()}


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()


class E5EncoderTransformer(BaseEstimator, TransformerMixin):
    """Encodes Persian texts into L2-normalized multilingual-e5-large embeddings."""

    def __init__(self, model_name: str = E5_MODEL, max_length: int = 256, batch_size: int = 16):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

    def _encode(self, X):
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        if not hasattr(self, "_model") or self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(device)
            self._model.eval()
            self._device = device

        texts = [f"query: {str(t)}" for t in X]
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self._device)
                out = self._model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_embs.append(pooled.cpu().numpy())
        return np.vstack(all_embs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_model", None)
        state.pop("_tokenizer", None)
        state.pop("_device", None)
        return state

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self._encode(X)


def build_and_save():
    df = pd.read_csv(FA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    texts = (title + " | " + comment).str.strip().tolist()
    y = df["hate_speech"].astype(str).str.strip().map(LABEL2ID).values

    pipe = Pipeline([
        ("e5", E5EncoderTransformer(model_name=E5_MODEL, max_length=256, batch_size=16)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    pipe.fit(texts, y)
    joblib.dump(pipe, OUT_PATH)
    print(f"Saved lightweight Farsi pipeline to {OUT_PATH}")
