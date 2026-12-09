# English Hugging Face experiment outputs

Results of Manthan's English transformer experiments (StereoQueerEval Subtask B, **binary** setup: `no` → not_hate, `yes_implicit`/`yes_explicit` → hate). Everything here was produced by the notebooks in `notebooks/english_hf_*.ipynb` (GPU runs on Kaggle, Tesla T4, seeds 42/43/44) and moved here unchanged. Full write-up: [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md).

All scores use the same 598 test comments as the English baselines (stratified 60/20/20 split, `random_state=42`).

| Where | What |
|---|---|
| `comparison/metrics/comparison_test.md` / `.csv` | **Model comparison table**: baselines and transformers on the test set |
| `comparison/metrics/transformers_all_seeds.csv` | validation and test scores of every run |
| `comparison/metrics/significance_vs_best_baseline.csv` | McNemar test and bootstrap interval vs the best baseline |
| `comparison/error_analysis/` | accuracy by original label, errors by stereotype, error overlap, comments for manual review |
| `<model>/metrics/` | per run: `*_test_metrics.json`, classification reports (`.txt`, `.json`, `.csv`), confusion matrix (`.csv`), `*_summary.json`, `<model>_all_seeds.csv` |
| `<model>/figures/` | test confusion matrices and training/validation curves (`.png`) |
| `<model>/logs/` | epoch-level logs (`*_epochs.csv`) and full trainer history (`*_training_history.json`) |
| `<model>/predictions/` | validation and test predictions with comment IDs and hate probability |
| `<model>/error_analysis/` | misclassified test comments per run |
| `<model>/configs/` | run configuration, hyperparameters, environment (GPU, versions), token-length check |
| `metrics/`, `predictions/` | the English TF-IDF baselines re-run on the same split (for comparison) |

`<model>` is one of `twitter_roberta`, `deberta_v3`, `hatebert`, `mdeberta_v3`. The run name gives the model and seed, e.g. `deberta_v3_seed42`.

Selected model: **DeBERTa-v3-base, seed 42**, chosen by validation macro-F1: validation 0.7466, test 0.7367. Its files are `deberta_v3/*/deberta_v3_seed42_*`. Model card and loading instructions: `models/english/deberta_v3_base_binary/README.md`.

Three-class runs (the official `no` / `yes_explicit` / `yes_implicit` labels) are in [`three_class/`](three_class/README.md); they do not change anything in this folder.

Paths inside some recorded configs (e.g. `saved_model_dir`) are the original Kaggle paths at training time and were left as recorded.
