# Farsi (FA) Hate Speech Model - Subtask B

- **Language:** Farsi / Persian (`FA`)
- **Task:** StereoQueerEval Subtask B (3-class hate-speech classification)
- **Model:** Frozen `intfloat/multilingual-e5-large` embeddings (`passage: ` prefix, maximum length 128) plus weighted `LogisticRegression` (`fa_weight=5.0`, auxiliary EN/IT/NL data)
- **5-fold development-set CV macro-F1:** `0.5619`
- **Held-out test score:** Not available
- **Labels:** `0`: `no`, `1`: `yes_explicit`, `2`: `yes_implicit`

`persian_subtask_b_e5_logreg.joblib` contains the classifier only. FastAPI resolves the pretrained E5 tokenizer and encoder from the Hugging Face cache or model hub on first use.
