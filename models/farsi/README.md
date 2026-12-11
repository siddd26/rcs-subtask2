# Farsi (FA) Hate Speech Model - Subtask B

- **Language:** Farsi / Persian (`FA`)
- **Task:** StereoQueerEval Subtask B (3-class hate speech classification)
- **Model:** Frozen `intfloat/multilingual-e5-large` + `LogisticRegression` (`yes_implicit_prob_multiplier=0.8`)
- **5-Fold CV Macro-F1:** `0.5970` (`no`: `0.7451`, `yes_explicit`: `0.6248`, `yes_implicit`: `0.4211`)
- **Labels:** `0`: `no`, `1`: `yes_explicit`, `2`: `yes_implicit`
