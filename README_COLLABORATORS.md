# Guide for Project Collaborators

This guide explains the project structure, how to access existing models and results, and how to contribute new experiments.

## Project Structure

| Directory | Purpose |
|---|---|
| `data/` | Datasets and train/validation/test splits |
| `models/` | Trained models and model configurations |
| `notebooks/` | Training, evaluation and experimentation notebooks |
| `output/` | Evaluation results, logs, predictions and reports |
| `src/` | Project source code and shared utilities |

## Using Existing Models

- Check the relevant language folder inside `models/`.
- Follow its README for model loading instructions and dependencies.
- Some model weights may be stored externally because of their size. Refer to the corresponding documentation for access instructions.
- Existing models are already trained; retraining is not required for inference.

## Running Experiments

- Use Google Colab or another GPU-enabled environment for transformer training when necessary.
- Check the relevant notebook for dataset paths, dependencies and execution instructions.
- Save new experiment results under the appropriate language folder in `output/`.
- Document model configurations, evaluation metrics and experiment details.

## Collaboration Guidelines

1. Do not modify original datasets or existing train/test splits without agreement.
2. Do not overwrite existing models, baselines, notebooks or results.
3. Keep new experiments in separate files and use descriptive names.
4. Use consistent evaluation metrics and data splits when comparing models.
5. Clearly document label mappings and whether a task uses binary or multiclass classification.
6. Update relevant README files whenever adding models, notebooks or results.
7. Avoid committing large model weights or generated files without discussing storage requirements with the group.

For task-specific requirements and evaluation guidelines, refer to the official StereoQueerEval documentation and the main project README.
