# Language notebooks

Place language-specific notebooks and their supporting experiment files here:

- `ENG/hate-speech_ENG.ipynb` — index linking the staged English workflow.
- `ENG/01_TaskB_EDA.ipynb` — English data checks and exploratory analysis.
- `ENG/02_TaskB_Preprocessing.ipynb` — English cleaning, label mapping, and fixed train/validation/test splits.
- `ENG/03_TaskB_Baseline_Modeling.ipynb` — English model selection, test evaluation, comparisons, and export of `model_ENG.joblib` / `model_ENG.pkl` to `models/english/`. Run preprocessing first.
- `english_hf_01_twitter_roberta.ipynb` … `english_hf_04_mdeberta_v3.ipynb` — English Hugging Face fine-tuning, one notebook per model (GPU; Colab or Kaggle). Each writes to `../output/english/<model>/` (binary result files removed from the repository on 2026-12-09; in Git history).
- `english_hf_05_comparison_error_analysis.ipynb` — compares the four models with the English baselines and writes `../output/english/comparison/` (CPU).
- `english_hf_build_notebooks.py` — generates the five `english_hf_*` notebooks; edit it rather than the notebooks.
- `Dutch/01_TaskB_EDA.ipynb` — Dutch Task B exploratory analysis.
- `Dutch/02_TaskB_Preprocessing.ipynb` — Dutch cleaning and data preparation.
- `Dutch/03_TaskB_Baseline_Modeling.ipynb` — Dutch baseline and BERTje experiments.
- `Dutch/data/` — original/cleaned comments and fixed train, validation, and test splits.
- `Dutch/models/` — saved Dutch baseline estimators and vectorizer.
- `Dutch/results/` — Dutch evaluation metrics, reports, and confusion matrices.
- `IT/` and `FA/` — add language work here when those notebooks are available.

The deployable Dutch BERTje checkpoint and tokenizer are stored separately under `../models/dutch/bertje_subtask_B_best/` and are integrated into the API. The checkpoint predicts the three original Dutch labels (`no`, `yes_explicit`, `yes_implicit`). Inference applies the whitespace normalization from the existing Dutch preprocessing notebook without changing case or punctuation.
