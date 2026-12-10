import argparse
import json
import os
import re
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

VALID_LABELS = {"no", "yes_explicit", "yes_implicit"}


def normalize_persian(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\u200c", " ")
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_input_texts(df: pd.DataFrame, cfg: dict) -> list:
    norm = bool(cfg.get("normalize_persian", True))
    prefix = str(cfg.get("prefix", "passage: "))
    texts = []
    for _, row in df.iterrows():
        title = str(row.get("yt_title") or "").strip()
        desc = str(row.get("yt_description") or "").strip()
        comment = str(row.get("yt_comment") or "").strip()
        if norm:
            title = normalize_persian(title)
            desc = normalize_persian(desc)
            comment = normalize_persian(comment)
        parts = []
        if comment and comment.lower() != "nan":
            parts.append(f"Comment: {comment}")
        if title and title.lower() != "nan":
            parts.append(f"Title: {title}")
        if desc and desc.lower() != "nan":
            parts.append(f"Description: {desc[:250]}")
        texts.append(prefix + " | ".join(parts))
    return texts


def encode_embeddings(texts: list, model_name: str, max_length: int = 128, batch_size: int = 32) -> np.ndarray:
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = torch.sum(out.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.cpu().numpy())
    return np.vstack(embs)


def main():
    parser = argparse.ArgumentParser(description="Run Persian Subtask B inference and export submission TSV.")
    parser.add_argument("--input", required=True, help="Path to input test/dev TSV file")
    parser.add_argument("--output", default="output/persian/pred_FA.tsv", help="Output predictions TSV path")
    parser.add_argument("--model", default="models/persian_subtask_b_e5_logreg.joblib", help="Saved classifier path")
    parser.add_argument("--config", default="models/persian_subtask_b_config.json", help="Saved config JSON path")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    clf = joblib.load(args.model)
    df = pd.read_csv(args.input, sep="\t")
    texts = build_input_texts(df, cfg)
    X = encode_embeddings(
        texts,
        model_name=cfg.get("encoder_model", "intfloat/multilingual-e5-large"),
        max_length=int(cfg.get("max_length", 128)),
    )
    probs = clf.predict_proba(X)
    classes = list(clf.classes_)

    mult = float(cfg.get("yes_implicit_prob_multiplier", 1.0))
    adjusted = probs.copy()
    if "yes_implicit" in classes:
        adjusted[:, classes.index("yes_implicit")] *= mult

    pred_indices = np.argmax(adjusted, axis=1)
    pred_labels = [classes[idx] for idx in pred_indices]

    assert len(pred_labels) == len(df), "Row count mismatch!"
    assert set(pred_labels).issubset(VALID_LABELS), f"Invalid labels produced: {set(pred_labels) - VALID_LABELS}"

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_df = pd.DataFrame({
        "StereoQueerEval_id": df["StereoQueerEval_id"],
        "hate_speech": pred_labels,
    })
    out_df.to_csv(args.output, sep="\t", index=False)
    print(f"Saved {len(out_df)} predictions to {args.output}")
    print("Predicted class counts:", dict(pd.Series(pred_labels).value_counts()))


if __name__ == "__main__":
    main()
