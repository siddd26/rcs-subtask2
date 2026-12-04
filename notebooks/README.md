# Language notebooks

Place language-specific notebooks and their supporting experiment files here:

- `ENG/hate-speech_ENG.ipynb` — index linking the staged English workflow.
- `ENG/01_TaskB_EDA.ipynb` — English data checks and exploratory analysis.
- `ENG/02_TaskB_Preprocessing.ipynb` — English cleaning, label mapping, and fixed train/validation/test splits.
- `ENG/03_TaskB_Baseline_Modeling.ipynb` — English model selection, test evaluation, comparisons, and export of `model_ENG.joblib` / `model_ENG.pkl` to `models/english/`. Run preprocessing first.
- `Dutch/01_TaskB_EDA.ipynb` — Dutch Task B exploratory analysis.
- `Dutch/02_TaskB_Preprocessing.ipynb` — Dutch cleaning and data preparation.
- `Dutch/03_TaskB_Baseline_Modeling.ipynb` — Dutch baseline and BERTje experiments.
- `Dutch/data/` — original/cleaned comments and fixed train, validation, and test splits.
- `Dutch/models/` — saved Dutch baseline estimators and vectorizer.
- `Dutch/results/` — Dutch evaluation metrics, reports, and confusion matrices.
- `IT/` and `FA/` — add language work here when those notebooks are available.

The deployable Dutch BERTje checkpoint and tokenizer are stored separately under `../models/dutch/bertje_subtask_B_best/`. The checkpoint predicts the three original Dutch labels (`no`, `yes_explicit`, `yes_implicit`). Its saved configuration expects pre-cleaned `yt_comment_clean` input; raw-text preprocessing still needs to be documented before adding it to the API.
