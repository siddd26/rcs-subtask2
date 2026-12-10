from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from src.export_persian_model import normalize_persian

INPUT_PATH = "StereoQueerEval_training/StereoQueerEval_FA_development.tsv"
OUTPUT_PATH = "results/fa_dev_bt.tsv"
TEXT_COL = "yt_comment"
LABEL_COL = "hate_speech"
MODEL = "facebook/nllb-200-distilled-600M"


def translate(texts: list[str], src: str, tgt: str, tok, mt, device: str) -> list[str]:
    tok.src_lang = src
    enc = tok(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    ).to(device)
    with torch.no_grad():
        out = mt.generate(
            **enc,
            forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
            num_beams=1,
            max_new_tokens=256,
        )
    return tok.batch_decode(out, skip_special_tokens=True)


def main() -> None:
    Path("results").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH, sep="\t", encoding="utf-8")

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Loading {MODEL} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    mt = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device)
    mt.eval()

    orig = [normalize_persian(str(t)) for t in df[TEXT_COL].fillna("")]
    bt_all = []

    for i in range(0, len(orig), 16):
        chunk = orig[i : i + 16]
        en = translate(chunk, "pes_Arab", "eng_Latn", tok, mt, device)
        fa = translate(en, "eng_Latn", "pes_Arab", tok, mt, device)
        bt_all.extend(normalize_persian(x) for x in fa)
        print(f"Translated {min(i + 16, len(orig))}/{len(orig)} rows", flush=True)

    df["clean_text"] = orig
    df["bt_text"] = bt_all
    df["subtask_b_label"] = df[LABEL_COL].astype(str).str.strip()
    df.to_csv(OUTPUT_PATH, sep="\t", index=False, encoding="utf-8")
    print(f"Saved: {OUTPUT_PATH} rows: {len(df)}", flush=True)


if __name__ == "__main__":
    main()
