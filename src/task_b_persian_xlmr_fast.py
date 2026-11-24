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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODEL_NAME = "xlm-roberta-base"
FA_FILE = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
AUX_FILES = [
    "StereoQueerEval_training/StereoQueerEval_EN_training.tsv",
    "StereoQueerEval_training/StereoQueerEval_IT_training.tsv",
    "StereoQueerEval_training/StereoQueerEval_NL_training.tsv",
]

LABEL2ID = {"no": 0, "yes_explicit": 1, "yes_implicit": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

MAX_LEN = 128
BATCH_SIZE = 32
AUX_SAMPLE_PER_FOLD = 1500
EPOCHS = 2
LR = 2e-5
SEED = 42


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_text(text: str) -> str:
    text = str(text)
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.\s*(?=[\u0600-\u06FF])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", encoding="utf-8")
    df.columns = df.columns.str.strip()
    title = df["yt_title"].fillna("").apply(normalize_text)
    comment = df["yt_comment"].fillna("").apply(normalize_text)
    df["text"] = (title + " | " + comment).str.strip()
    df["label"] = df["hate_speech"].astype(str).str.strip().map(LABEL2ID)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    return df


class HateSpeechDataset(Dataset):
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


def run_fast_cv():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device} | Model: {MODEL_NAME}", flush=True)

    fa_df = load_tsv(FA_FILE)
    aux_dfs = [load_tsv(p) for p in AUX_FILES if os.path.exists(p)]
    aux_df = pd.concat(aux_dfs, ignore_index=True) if aux_dfs else pd.DataFrame(columns=fa_df.columns)
    print(f"Loaded FA rows: {len(fa_df)} | Total Aux rows: {len(aux_df)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_preds = np.zeros(len(fa_df), dtype=int)
    oof_probs = np.zeros((len(fa_df), 3), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(cv.split(fa_df["text"], fa_df["label"]), 1):
        t0 = time.time()
        fa_train = fa_df.iloc[train_idx]
        fa_val = fa_df.iloc[val_idx]

        if len(aux_df) > AUX_SAMPLE_PER_FOLD:
            aux_sub, _ = train_test_split(
                aux_df,
                train_size=AUX_SAMPLE_PER_FOLD,
                stratify=aux_df["label"],
                random_state=SEED + fold,
            )
        else:
            aux_sub = aux_df

        fa_train_up = pd.concat([fa_train] * 6, ignore_index=True)
        train_df = pd.concat([aux_sub, fa_train_up], ignore_index=True).sample(frac=1.0, random_state=SEED + fold)

        classes = np.array([0, 1, 2])
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_df["label"].values)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device))

        print(f"\n--- Fold {fold}/5 | Train rows: {len(train_df)} | Tokenizing... ---", flush=True)
        train_ds = HateSpeechDataset(train_df["text"], train_df["label"], tokenizer, MAX_LEN)
        val_ds = HateSpeechDataset(fa_val["text"], fa_val["label"], tokenizer, MAX_LEN)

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
        best_fold_preds = None
        best_fold_probs = None

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for step, batch in enumerate(train_loader, 1):
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

                if step % 20 == 0 or step == len(train_loader):
                    print(f"  Fold {fold} Ep {epoch} | Step {step}/{len(train_loader)} | Loss {total_loss/step:.4f}", flush=True)

            model.eval()
            val_preds_list, val_probs_list = [], []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    val_probs_list.append(probs)
                    val_preds_list.append(np.argmax(probs, axis=-1))

            val_probs = np.vstack(val_probs_list)
            val_preds = np.concatenate(val_preds_list)
            val_f1 = f1_score(fa_val["label"].values, val_preds, average="macro")
            print(f"Fold {fold} Ep {epoch} done in {time.time()-t0:.1f}s | FA Val Macro-F1: {val_f1:.4f}", flush=True)

            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_fold_preds = val_preds
                best_fold_probs = val_probs

        oof_preds[val_idx] = best_fold_preds
        oof_probs[val_idx] = best_fold_probs

    y_true = fa_df["label"].values
    overall_f1 = f1_score(y_true, oof_preds, average="macro")
    target_names = ["no", "yes_explicit", "yes_implicit"]
    print("\n==========================================", flush=True)
    print(f"Overall 5-Fold OOF Macro-F1 (XLM-R Fast): {overall_f1:.4f}", flush=True)
    print("==========================================", flush=True)
    print(classification_report(y_true, oof_preds, target_names=target_names, digits=4), flush=True)
    print("Confusion Matrix (rows=true, cols=pred):", flush=True)
    print(pd.DataFrame(confusion_matrix(y_true, oof_preds), index=target_names, columns=target_names), flush=True)

    out_df = fa_df[["StereoQueerEval_id", "yt_title", "yt_comment", "hate_speech"]].copy()
    out_df["pred_label"] = [ID2LABEL[i] for i in oof_preds]
    out_df["prob_no"] = oof_probs[:, 0]
    out_df["prob_yes_explicit"] = oof_probs[:, 1]
    out_df["prob_yes_implicit"] = oof_probs[:, 2]
    out_df.to_csv("results/fa_xlmr_oof_predictions.tsv", sep="\t", index=False)
    print("Saved OOF predictions to results/fa_xlmr_oof_predictions.tsv", flush=True)


if __name__ == "__main__":
    run_fast_cv()
