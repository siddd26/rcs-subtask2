import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODEL_NAME = "HooshvareLab/bert-fa-base-uncased"
FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
LABELS = ["no", "yes_explicit", "yes_implicit"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
ID2LABEL = {i: k for i, k in enumerate(LABELS)}

MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
UPSAMPLE = 3
SEED = 42


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_persian(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()


class PersianDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_parsbert_v2():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device} | Model: {MODEL_NAME}", flush=True)

    df = pd.read_csv(FA_FILE, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()

    title = df["yt_title"].fillna("").apply(normalize_persian)
    comment = df["yt_comment"].fillna("").apply(normalize_persian)
    text = (title + " | " + comment).str.strip()
    y = df["hate_speech"].astype(str).str.strip().map(LABEL2ID).values

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros((len(df), 3), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(cv.split(text, y), 1):
        t0 = time.time()
        tr_texts = pd.concat([text.iloc[train_idx]] * UPSAMPLE, ignore_index=True)
        tr_labels = np.tile(y[train_idx], UPSAMPLE)

        weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1, 2]), y=tr_labels)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device))

        train_ds = PersianDataset(tr_texts, tr_labels, tokenizer, MAX_LEN)
        val_ds = PersianDataset(text.iloc[val_idx], y[val_idx], tokenizer, MAX_LEN)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
        )

        best_val_f1 = -1.0
        best_preds = None
        best_probs = None

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                loss = loss_fn(logits, batch["labels"].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            model.eval()
            val_preds_list, val_probs_list = [], []
            with torch.no_grad():
                for batch in val_loader:
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    val_probs_list.append(probs)
                    val_preds_list.append(np.argmax(probs, axis=-1))

            val_probs = np.vstack(val_probs_list)
            val_preds = np.concatenate(val_preds_list)
            val_f1 = f1_score(y[val_idx], val_preds, average="macro")
            print(
                f"Fold {fold} Ep {epoch}/{EPOCHS} ({time.time()-t0:.1f}s) | "
                f"Loss {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}",
                flush=True,
            )
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_preds = val_preds
                best_probs = val_probs

        oof_preds[val_idx] = best_preds
        oof_probs[val_idx] = best_probs

    overall_f1 = f1_score(y, oof_preds, average="macro")
    print("\n==========================================", flush=True)
    print(f"Overall 5-Fold OOF Macro-F1 (ParsBERT v2): {overall_f1:.4f}", flush=True)
    print("==========================================", flush=True)
    print(classification_report(y, oof_preds, target_names=LABELS, digits=4), flush=True)
    print("Confusion Matrix (rows=true, cols=pred):", flush=True)
    print(pd.DataFrame(confusion_matrix(y, oof_preds), index=LABELS, columns=LABELS), flush=True)

    out_df = df[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech"]].copy()
    out_df["pred_label"] = [ID2LABEL[i] for i in oof_preds]
    out_df["prob_no"] = oof_probs[:, 0]
    out_df["prob_yes_explicit"] = oof_probs[:, 1]
    out_df["prob_yes_implicit"] = oof_probs[:, 2]
    out_df.to_csv("results/fa_parsbert_v2_oof_predictions.tsv", sep="\t", index=False)
    print("Saved ParsBERT v2 OOF predictions to results/fa_parsbert_v2_oof_predictions.tsv", flush=True)


if __name__ == "__main__":
    run_parsbert_v2()
