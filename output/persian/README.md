# Persian (FA) — Subtask B: Hate Speech Classification (3-Class)

## 1. Dataset & Experimental Setup
- **Dataset:** `StereoQueerEval_training/StereoQueerEval_FA_development.tsv` (**100** Persian YouTube comments)
- **Classes:** `no` (53), `yes_explicit` (30), `yes_implicit` (17)
- **Evaluation Protocol:** Strict **5-fold stratified cross-validation** (`random_state=42`) on Persian (`FA`), evaluated via **Macro-F1** to account for class imbalance in `yes_implicit`. All normalization, sample weighting, and threshold calibration steps are fit strictly inside each training fold with zero data leakage.

## 2. Methodology & Cross-Lingual Transfer
Because the Persian dataset contains only 100 examples, each Persian training fold (80 samples) was augmented with **7,627** labeled examples from **English (`EN`, 2,989)**, **Italian (`IT`, 2,400)**, and **Dutch (`NL`, 2,238)** using consistent label mappings (`no` -> 0, `yes_explicit` -> 1, `yes_implicit` -> 2), while validation folds remained strictly Persian-only.

- **Text Normalization:** `normalize_persian` (unifying Arabic/Persian Unicode characters such as `ي`->`ی` and `ك`->`ک`, and stripping zero-width/diacritic noise).
- **Encoder:** `intfloat/multilingual-e5-large` (frozen, `"passage: "` prefix, `max_length=128`, attention-masked mean pooling, L2-normalized embeddings).
- **Classifier:** `LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")` with sample weighting (`1.0` for `EN`/`IT`/`NL`, `fa_weight=3.0` for `FA`) and inner-fold probability threshold calibration (`yes_implicit` multiplier `0.8`).

## 3. Model Comparison (5-Fold Stratified CV on Persian)

| Model Family | Paradigm | Training Data | Key Configuration | 5-Fold `FA` Macro-F1 |
|---|---|---|---:|---:|
| `xlm-roberta-base` | Fine-tuned Transformer | `FA` only | End-to-end fine-tuning | 0.3709 |
| `ParsBERT` (`bert-fa-zwnj-base`) | Fine-tuned Monolingual BERT | `FA` only | Persian-specific backbone (`v1`/`v2`) | ~0.41–0.44 |
| `TF-IDF` (Word + Char N-grams) | Lexical Linear Model | `FA` only | Subword & word n-grams | ~0.40 |
| `E5-Large` + `ParsBERT` Ensemble | Monolingual Stacking / Blend | `FA` only | OOF probability blend (baseline) | 0.4678 |
| `mDeBERTa-v3-base-mnli-xnli` | Cross-Lingual NLI Encoder | `EN+IT+NL + FA` | Frozen mean-pooled (`w=1.0` / `w=5.0`) | 0.3600 / 0.3483 |
| `multilingual-e5-large` + `LogReg` | Cross-Lingual + `NLLB-200` BT | `EN+IT+NL + FA + BT` | Synthetic `FA->EN->FA` augmentation | 0.5397–0.5451 |
| `multilingual-e5-large` + `LogReg` | Cross-Lingual (`C=1.0`, `w=5.0`) | `EN+IT+NL + FA` | `max_len=128`, raw argmax | 0.5619 |
| `multilingual-e5-large` + `LogReg` | Cross-Lingual (`C=2.0`, `w=5.0`) | `EN+IT+NL + FA` | `max_len=128`, raw argmax | 0.5815 |
| **`multilingual-e5-large` + `LogReg`** | **Cross-Lingual + Threshold Tuning** | **`EN+IT+NL + FA`** | **`C=2.0`, `fa_weight=3.0`, nested threshold** | **0.5970** |

## 4. Per-Class Performance (Final Model — 5-Fold OOF)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `no` | 0.7200 | 0.6792 | 0.6990 | 53 |
| `yes_explicit` | 0.5278 | 0.6333 | 0.5758 | 30 |
| `yes_implicit` | 0.5714 | 0.4706 | 0.5161 | 17 |
| **Macro Avg / Accuracy** | **0.6064** | **0.5944** | **0.5970** | **100 (Acc: 63.0%)** |

## 5. Key Findings & Artifacts
- **Cross-lingual transfer + calibration (+0.1292 Macro-F1):** Combining `EN+IT+NL` with `FA` (`C=2.0`, `fa_weight=3.0`) and nested probability threshold tuning raised 5-fold Macro-F1 from `0.4678` to **0.5970**.
- **Shorter sequence length (`max_length=128`):** Reduced padding dilution on short YouTube comments compared to `256`.
- **Negative findings:** `NLLB-200` back-translation flattened Persian idioms/implicit cues (`0.5397–0.5451`), and frozen `mDeBERTa-v3-base-mnli-xnli` features failed to recall `yes_implicit` (`0.0000` F1).
- **Artifacts on branch `Abhishek`:**
  - Reproducible notebook: `persian_subtask_b_handoff.ipynb`
  - Training script: `src/task_b_persian_e5_crosslingual.py`
  - Model config: `models/persian_subtask_b_config.json`
  - Exported classifier weights: `models/persian_subtask_b_e5_logreg.joblib`
