"""Grouped-CV TF-IDF model comparisons for the Italian Subtask B task."""

from collections import Counter

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from splits import video_group_keys


def _input_text(frame, mode):
    comment = frame["yt_comment"].fillna("").astype(str)
    if mode == "comment_only":
        return comment.tolist()
    if mode == "comment_first":
        title = frame["yt_title"].fillna("").astype(str)
        description = frame["yt_description"].fillna("").astype(str)
        return (
            "COMMENT: "
            + comment
            + " TITLE: "
            + title
            + " DESCRIPTION: "
            + description
        ).tolist()
    raise ValueError(f"Unknown text input mode: {mode}")


def _metric_record(name, y_true, predictions, class_labels, config, cv_score=None):
    per_class_f1 = f1_score(
        y_true,
        predictions,
        labels=class_labels,
        average=None,
        zero_division=0,
    )
    confusion = confusion_matrix(y_true, predictions, labels=class_labels)
    errors = Counter(
        (str(gold), str(predicted))
        for gold, predicted in zip(y_true, predictions)
        if gold != predicted
    )
    result = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "validation_macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "per_class_f1": {
            str(label): float(score)
            for label, score in zip(class_labels, per_class_f1)
        },
        "confusion_matrix": confusion.tolist(),
        "aggregate_error_counts": {
            f"{gold}->{predicted}": count
            for (gold, predicted), count in sorted(errors.items())
        },
        "configuration": config,
    }
    if cv_score is not None:
        result["train_group_cv_macro_f1"] = float(cv_score)
    return result


def _base_model_specs(seed):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=3000),
            {
                "classifier__C": [1.0, 3.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "Linear SVM",
            LinearSVC(max_iter=5000, random_state=seed),
            {
                "classifier__C": [0.5, 1.0, 3.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "Multinomial Naive Bayes",
            MultinomialNB(),
            {"classifier__alpha": [0.1, 1.0]},
        ),
        (
            "SGDClassifier",
            SGDClassifier(max_iter=3000, random_state=seed),
            {
                "classifier__loss": ["hinge", "log_loss"],
                "classifier__alpha": [1e-4, 1e-3],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "Complement Naive Bayes",
            ComplementNB(),
            {"classifier__alpha": [0.1, 1.0]},
        ),
    ], vectorizer


def _improved_tfidf_model():
    def tfidf_word():
        return TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )

    def tfidf_char():
        return TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
        )

    comment_block = FeatureUnion(
        [("word", tfidf_word()), ("char_wb", tfidf_char())]
    )
    title_block = FeatureUnion(
        [("word", tfidf_word()), ("char_wb", tfidf_char())]
    )
    features = ColumnTransformer(
        [
            ("comment", comment_block, "yt_comment"),
            ("title", title_block, "yt_title"),
        ],
        transformer_weights={"title": 0.3},
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    C=3,
                    max_iter=3000,
                ),
            ),
        ]
    )


def run_tfidf_experiments(train_frame, validation_frame, seed=42):
    """Tune on train-only title-grouped CV and score candidates on validation."""
    y_train = train_frame["hate_speech"].astype(str).to_numpy()
    y_validation = validation_frame["hate_speech"].astype(str).to_numpy()
    class_labels = sorted(np.unique(y_train))
    train_groups = video_group_keys(train_frame["yt_title"].to_numpy())
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    specs, vectorizer = _base_model_specs(seed)

    results = []
    estimators = {}
    predictions = {}
    for mode in ("comment_only", "comment_first"):
        x_train = _input_text(train_frame, mode)
        x_validation = _input_text(validation_frame, mode)
        for model_name, classifier, parameter_grid in specs:
            estimator = Pipeline(
                [
                    ("tfidf", vectorizer),
                    ("classifier", classifier),
                ]
            )
            search = GridSearchCV(
                estimator,
                parameter_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=1,
                refit=True,
            )
            search.fit(x_train, y_train, groups=train_groups)
            model_key = f"{model_name} ({mode.replace('_', ' ')})"
            model_predictions = search.predict(x_validation)
            config = {
                "input_mode": mode,
                "tfidf": {
                    "lowercase": True,
                    "ngram_range": [1, 2],
                    "min_df": 2,
                    "sublinear_tf": True,
                },
                "best_params": {
                    key: str(value) for key, value in search.best_params_.items()
                },
                "cv": "StratifiedGroupKFold(5, shuffle=True, random_state=42)",
            }
            results.append(
                _metric_record(
                    model_key,
                    y_validation,
                    model_predictions,
                    class_labels,
                    config,
                    cv_score=search.best_score_,
                )
            )
            estimators[model_key] = search.best_estimator_
            predictions[model_key] = model_predictions

    improved_model = _improved_tfidf_model()
    train_fields = train_frame[["yt_comment", "yt_title"]].fillna("").astype(str)
    validation_fields = (
        validation_frame[["yt_comment", "yt_title"]].fillna("").astype(str)
    )
    cv_results = cross_validate(
        improved_model,
        train_fields,
        y_train,
        groups=train_groups,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
        return_train_score=False,
    )
    improved_model.fit(train_fields, y_train)
    improved_predictions = improved_model.predict(validation_fields)
    improved_key = "Improved TF-IDF (comment + title block)"
    improved_config = {
        "comment_features": "lowercased word 1-2grams + char_wb 2-5grams",
        "title_features": "separate lowercased word 1-2grams + char_wb 2-5grams",
        "min_df": 2,
        "sublinear_tf": True,
        "title_block_weight": 0.3,
        "classifier": (
            "LogisticRegression(class_weight='balanced', C=3, max_iter=3000)"
        ),
        "cv": "StratifiedGroupKFold(5, shuffle=True, random_state=42)",
    }
    results.append(
        _metric_record(
            improved_key,
            y_validation,
            improved_predictions,
            class_labels,
            improved_config,
            cv_score=float(np.mean(cv_results["test_score"])),
        )
    )
    estimators[improved_key] = improved_model
    predictions[improved_key] = improved_predictions
    return {
        "results": results,
        "estimators": estimators,
        "predictions": predictions,
        "class_labels": class_labels,
    }
