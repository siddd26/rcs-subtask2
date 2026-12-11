"""Language-aware routing for the project's independent hate-speech models."""

from __future__ import annotations

import importlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

ROOT_DIR = Path(__file__).resolve().parent
SUPPORTED_LANGUAGES = {"EN", "NL", "IT", "FA"}

# Add a language only after its model, preprocessing, and label mapping are confirmed.
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "EN": {
        "name": "English Hate Speech Model",
        "type": "sklearn_pipeline",
        # Three-class English TF-IDF baseline (official Subtask B labels); see
        # models/english/model_ENG_3class.json. The earlier binary model
        # (models/english/model_ENG.joblib, labels {0: "Not Hate Speech",
        # 1: "Hate Speech"}, hate_class_ids [1]) is kept in the repository.
        "path": "models/english/model_ENG_3class.joblib",
        "preprocessor": "english",
        "labels": {0: "no", 1: "yes_explicit", 2: "yes_implicit"},
        "hate_class_ids": [1, 2],
    },
    "NL": {
        "name": "Dutch BERTje Hate Speech Model",
        "type": "hf_bert",
        "path": "models/dutch/bertje_subtask_B_best",
        "tokenizer_path": "models/dutch/bertje_subtask_B_best",
        "preprocessor": "dutch",
        "labels": {0: "no", 1: "yes_explicit", 2: "yes_implicit"},
        "hate_class_ids": [1, 2],
        "max_length": 128,
        "truncation": True,
        "padding": "max_length",
    },
    "FA": {
        "name": "Farsi Hate Speech Model (E5-Large + LogReg)",
        "type": "e5_classifier",
        "path": "models/farsi/persian_subtask_b_e5_logreg.joblib",
        "model_config_path": "models/farsi/persian_subtask_b_config.json",
        "preprocessor": "src.persian_text:normalize_persian",
        "labels": {0: "no", 1: "yes_explicit", 2: "yes_implicit"},
        "hate_class_ids": [1, 2],
    },
}

LANGUAGE_NAMES = {
    "EN": "English",
    "NL": "Dutch",
    "IT": "Italian",
    "FA": "Farsi",
}

logger = logging.getLogger(__name__)


class ModelManagerError(RuntimeError):
    """Base error for language detection and model integration issues."""


class LanguageDetectionError(ModelManagerError):
    """Raised when text is too short or ambiguous for automatic routing."""


class UnsupportedLanguageError(ModelManagerError):
    """Raised when the detected or requested language is not supported."""


class ModelNotConfiguredError(ModelManagerError):
    """Raised when a supported language has no integrated model yet."""


class ModelFileNotFoundError(ModelManagerError):
    """Raised when a configured model or tokenizer file is missing."""


class HateSpeechModelManager:
    """Detect input language, lazily load its model, and return a uniform result."""

    def __init__(
        self, registry: Optional[Mapping[str, Mapping[str, Any]]] = None
    ) -> None:
        self.registry = {
            language.upper(): dict(config)
            for language, config in (
                registry if registry is not None else MODEL_REGISTRY
            ).items()
        }
        self._loaded_models: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _normalize_language(language: str) -> str:
        normalized = language.strip().upper()
        if normalized not in SUPPORTED_LANGUAGES:
            supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
            raise UnsupportedLanguageError(
                f"Language code {language!r} is not supported. "
                f"Supported codes: {supported}."
            )
        return normalized

    @staticmethod
    def _detect_language(text: str) -> str:
        if len(re.sub(r"\W", "", text, flags=re.UNICODE)) < 20:
            raise LanguageDetectionError(
                "Text is too short for reliable language detection. "
                "Pass language='EN', 'NL', 'IT', or 'FA' explicitly."
            )

        try:
            from langdetect import DetectorFactory, LangDetectException, detect_langs
        except ImportError as exc:
            raise ImportError(
                "Automatic detection requires langdetect. Install project "
                "dependencies with: pip install -r requirements.txt"
            ) from exc

        DetectorFactory.seed = 0
        try:
            candidates = detect_langs(text)
        except LangDetectException as exc:
            raise LanguageDetectionError(
                "Could not determine the input language. Provide a longer "
                "sample or pass a language code explicitly."
            ) from exc

        if not candidates:
            raise LanguageDetectionError(
                "Could not determine the input language. Pass a language "
                "code explicitly."
            )

        confident_segment_languages = set()
        segments = re.split(r"(?<=[.!?؟])\s+|\n+", text)
        for segment in segments:
            if len(re.sub(r"\W", "", segment, flags=re.UNICODE)) < 20:
                continue
            try:
                segment_candidates = detect_langs(segment)
            except LangDetectException:
                continue
            segment_best = segment_candidates[0]
            segment_second = (
                segment_candidates[1].prob if len(segment_candidates) > 1 else 0.0
            )
            segment_language = segment_best.lang.upper()
            if (
                segment_language in SUPPORTED_LANGUAGES
                and segment_best.prob >= 0.90
                and segment_best.prob - segment_second >= 0.20
            ):
                confident_segment_languages.add(segment_language)

        if len(confident_segment_languages) > 1:
            languages = ", ".join(sorted(confident_segment_languages))
            raise LanguageDetectionError(
                f"The text appears to mix supported languages ({languages}). "
                "Submit one language at a time or pass the intended language "
                "code explicitly."
            )

        best = candidates[0]
        second_probability = candidates[1].prob if len(candidates) > 1 else 0.0
        if best.prob < 0.80 or best.prob - second_probability < 0.20:
            raise LanguageDetectionError(
                "Language detection is uncertain "
                f"({best.lang}: {best.prob:.2f}). Pass language='EN', 'NL', "
                "'IT', or 'FA' explicitly."
            )
        return best.lang.upper()

    def resolve_language(self, text: str, language: Optional[str] = None) -> str:
        """Return the normalized language code, detecting it when not provided."""
        if language is not None:
            return self._normalize_language(language)
        return self._normalize_language(self._detect_language(text))

    @staticmethod
    def _resolve_path(path_value: str | Path) -> Path:
        path = Path(path_value)
        return path if path.is_absolute() else ROOT_DIR / path

    @staticmethod
    def _check_path(path: Path, purpose: str) -> None:
        if not path.exists():
            raise ModelFileNotFoundError(
                f"The configured {purpose} was not found: {path}. "
                "Check the language model configuration and add the required "
                "model/tokenizer files."
            )

    @staticmethod
    def _import_callable(specification: str) -> Callable[..., Any]:
        if ":" not in specification:
            raise ValueError(
                "A configured preprocessor, model_factory, or tokenizer_factory "
                "must use "
                "'python.module:callable_name' format."
            )
        module_name, callable_name = specification.split(":", 1)
        function = getattr(importlib.import_module(module_name), callable_name)
        if not callable(function):
            raise TypeError(f"Configured object {specification!r} is not callable.")
        return function

    @staticmethod
    def _clean_english(text: str) -> str:
        """Match clean_text() in notebooks/ENG/02_TaskB_Preprocessing.ipynb."""
        text = text.lower()
        text = re.sub(r"\[(?:url|channel|email)\]", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _clean_dutch(text: str) -> str:
        """Match the whitespace normalization in the Dutch preprocessing notebook."""
        return re.sub(r"\s+", " ", text).strip()

    def _preprocess(self, text: str, config: Mapping[str, Any]) -> str:
        preprocessor = config.get("preprocessor")
        if preprocessor is None:
            return text
        if preprocessor == "english":
            return self._clean_english(text)
        if preprocessor == "dutch":
            return self._clean_dutch(text)
        return self._import_callable(str(preprocessor))(text)

    @staticmethod
    def _load_joblib(path: Path) -> Any:
        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "Loading sklearn models requires joblib. Install with: "
                "pip install -r requirements.txt"
            ) from exc
        return joblib.load(path)

    def _load_model(self, language: str) -> dict[str, Any]:
        if language in self._loaded_models:
            return self._loaded_models[language]
        if language not in self.registry:
            raise ModelNotConfiguredError(
                f"No {LANGUAGE_NAMES[language]} ({language}) model is integrated "
                "yet. Request the trained model files, original preprocessing "
                "and tokenizer/vectorizer if separate, architecture/factory for "
                "PyTorch state dictionaries, and verified label mapping from "
                "that language's team member."
            )

        config = self.registry[language]
        model_type = config.get("type")
        loaded: dict[str, Any] = {"config": config, "type": model_type}

        if model_type in {"sklearn_pipeline", "sklearn_separate"}:
            if model_type == "sklearn_pipeline":
                model_path = self._resolve_path(config["path"])
                self._check_path(model_path, f"{language} model")
                loaded["model"] = self._load_joblib(model_path)
            else:
                model_path = self._resolve_path(config["model_path"])
                vectorizer_path = self._resolve_path(config["vectorizer_path"])
                self._check_path(model_path, f"{language} classifier")
                self._check_path(vectorizer_path, f"{language} vectorizer")
                loaded["model"] = self._load_joblib(model_path)
                loaded["vectorizer"] = self._load_joblib(vectorizer_path)

        elif model_type == "e5_classifier":
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "Farsi E5 models require torch and transformers. "
                    "Install them using the instructions in README.md."
                ) from exc

            model_path = self._resolve_path(config["path"])
            model_config_path = self._resolve_path(config["model_config_path"])
            self._check_path(model_path, f"{language} classifier")
            self._check_path(model_config_path, f"{language} model config")
            metadata = json.loads(model_config_path.read_text(encoding="utf-8"))
            backbone_model = metadata.get("backbone_model")
            if not isinstance(backbone_model, str) or not backbone_model:
                raise ValueError(
                    f"The {language} model config must specify a backbone_model."
                )

            loaded["metadata"] = metadata
            loaded["model"] = self._load_joblib(model_path)
            loaded["tokenizer"] = AutoTokenizer.from_pretrained(backbone_model)
            loaded["encoder"] = AutoModel.from_pretrained(backbone_model)
            loaded["device"] = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            loaded["encoder"].to(loaded["device"])
            loaded["encoder"].eval()

        elif model_type == "hf_bert":
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "Hugging Face models require torch and transformers. "
                    "Install them using the instructions in README.md."
                ) from exc

            model_path = self._resolve_path(config["path"])
            tokenizer_path = self._resolve_path(
                config.get("tokenizer_path", config["path"])
            )
            self._check_path(model_path, f"{language} Hugging Face model")
            self._check_path(tokenizer_path, f"{language} tokenizer")
            loaded["tokenizer"] = AutoTokenizer.from_pretrained(str(tokenizer_path))
            loaded["model"] = AutoModelForSequenceClassification.from_pretrained(
                str(model_path)
            )
            loaded["device"] = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            loaded["model"].to(loaded["device"])
            loaded["model"].eval()

        elif model_type in {"torchscript", "custom_pytorch"}:
            try:
                import torch
            except ImportError as exc:
                raise ImportError(
                    "PyTorch model loading requires torch. "
                    "Install it using the instructions in README.md."
                ) from exc

            if model_type == "custom_pytorch" and config.get("tokenizer_factory"):
                tokenizer_factory = self._import_callable(config["tokenizer_factory"])
                loaded["tokenizer"] = tokenizer_factory(
                    **config.get("tokenizer_kwargs", {})
                )
            else:
                try:
                    from transformers import AutoTokenizer
                except ImportError as exc:
                    raise ImportError(
                        "This tokenized model requires transformers. Install it "
                        "using the instructions in README.md."
                    ) from exc
                tokenizer_path = self._resolve_path(config["tokenizer_path"])
                self._check_path(tokenizer_path, f"{language} tokenizer")
                loaded["tokenizer"] = AutoTokenizer.from_pretrained(
                    str(tokenizer_path)
                )
            loaded["device"] = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            if model_type == "torchscript":
                model_path = self._resolve_path(config["path"])
                self._check_path(model_path, f"{language} TorchScript model")
                loaded["model"] = torch.jit.load(
                    str(model_path), map_location=loaded["device"]
                )
            else:
                weights_path = self._resolve_path(config["weights_path"])
                self._check_path(weights_path, f"{language} PyTorch state dictionary")
                factory = self._import_callable(config["model_factory"])
                model = factory(**config.get("factory_kwargs", {}))
                try:
                    state = torch.load(
                        str(weights_path), map_location="cpu", weights_only=True
                    )
                except TypeError:
                    # Older PyTorch versions do not support weights_only.
                    state = torch.load(str(weights_path), map_location="cpu")
                if isinstance(state, Mapping):
                    state = state.get(
                        "state_dict", state.get("model_state_dict", state)
                    )
                model.load_state_dict(state)
                loaded["model"] = model

            loaded["model"].to(loaded["device"])
            loaded["model"].eval()

        else:
            raise ValueError(
                f"Unsupported model type {model_type!r} for {language}. "
                "Expected sklearn_pipeline, sklearn_separate, e5_classifier, "
                "hf_bert, torchscript, or custom_pytorch."
            )

        self._loaded_models[language] = loaded
        logger.info("Loaded %s for %s", config.get("name", language), language)
        return loaded

    @staticmethod
    def _get_label(
        config: Mapping[str, Any], class_id: Any, model: Any
    ) -> str:
        labels = config.get("labels")
        if labels is None and hasattr(model, "config"):
            labels = getattr(model.config, "id2label", None)
            if labels and all(
                str(value).upper().startswith("LABEL_")
                for value in labels.values()
            ):
                labels = None
        if not labels:
            raise ValueError(
                "No verified output-label mapping is configured for this model."
            )

        key = class_id.item() if hasattr(class_id, "item") else class_id
        label = labels.get(key, labels.get(str(key)))
        if label is None:
            raise ValueError(
                f"Class {key!r} has no entry in the configured label mapping."
            )
        return str(label)

    def _predict_sklearn(
        self, loaded: Mapping[str, Any], text: str
    ) -> tuple[Any, Optional[float], Optional[float]]:
        config = loaded["config"]
        processed = self._preprocess(text, config)
        model = loaded["model"]
        features = (
            loaded["vectorizer"].transform([processed])
            if loaded["type"] == "sklearn_separate"
            else [processed]
        )
        return self._predict_classifier(
            model, features, config.get("hate_class_ids")
        )

    @staticmethod
    def _predict_classifier(
        model: Any, features: Any, hate_class_ids: Optional[list[int]]
    ) -> tuple[Any, Optional[float], Optional[float]]:
        predicted_class = model.predict(features)[0]
        confidence = None
        hate_score = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            classes = getattr(model, "classes_", None)
            if classes is not None:
                class_ids = [
                    class_value.item()
                    if hasattr(class_value, "item")
                    else class_value
                    for class_value in classes
                ]
                predicted = (
                    predicted_class.item()
                    if hasattr(predicted_class, "item")
                    else predicted_class
                )
                for index, class_id in enumerate(class_ids):
                    if class_id == predicted:
                        confidence = float(probabilities[index])
                if hate_class_ids is not None:
                    hate_score = sum(
                        float(probabilities[index])
                        for index, class_id in enumerate(class_ids)
                        if class_id in hate_class_ids
                    )
        return predicted_class, confidence, hate_score

    def _predict_e5_classifier(
        self, loaded: Mapping[str, Any], text: str
    ) -> tuple[Any, Optional[float], Optional[float]]:
        import torch

        metadata = loaded["metadata"]
        processed = self._preprocess(text, loaded["config"])
        encoded = loaded["tokenizer"](
            [f"{metadata['prefix']}{processed}"],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=int(metadata["max_length"]),
        )
        encoded = {key: value.to(loaded["device"]) for key, value in encoded.items()}
        with torch.no_grad():
            token_embeddings = loaded["encoder"](**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(
            min=1e-9
        )
        embeddings = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
        return self._predict_classifier(
            loaded["model"],
            embeddings,
            loaded["config"].get("hate_class_ids"),
        )

    @staticmethod
    def _extract_logits(output: Any) -> Any:
        if hasattr(output, "logits"):
            return output.logits
        if isinstance(output, (tuple, list)):
            return output[0]
        if isinstance(output, Mapping) and "logits" in output:
            return output["logits"]
        return output

    def _predict_torch(
        self, loaded: Mapping[str, Any], text: str
    ) -> tuple[int, float, Optional[float]]:
        import torch

        config = loaded["config"]
        processed = self._preprocess(text, config)
        encoded = loaded["tokenizer"](
            processed,
            return_tensors="pt",
            truncation=config.get("truncation", True),
            padding=config.get("padding", True),
            max_length=int(config.get("max_length", 256)),
        )
        encoded = {key: value.to(loaded["device"]) for key, value in encoded.items()}
        with torch.no_grad():
            output = loaded["model"](**encoded)
        logits = self._extract_logits(output)
        probabilities = torch.softmax(logits, dim=-1)[0]
        class_id = int(torch.argmax(probabilities).item())
        hate_class_ids = config.get("hate_class_ids")
        hate_score = None
        if hate_class_ids is not None:
            hate_score = sum(
                float(probabilities[hate_class_id].item())
                for hate_class_id in hate_class_ids
            )
        return class_id, float(probabilities[class_id].item()), hate_score

    def predict(
        self, text: str, language: Optional[str] = None
    ) -> dict[str, Any]:
        """Predict one comment and return a standard result."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        language_code = self.resolve_language(text, language)
        loaded = self._load_model(language_code)
        if loaded["type"] in {"sklearn_pipeline", "sklearn_separate"}:
            class_id, confidence, hate_score = self._predict_sklearn(loaded, text)
        elif loaded["type"] == "e5_classifier":
            class_id, confidence, hate_score = self._predict_e5_classifier(
                loaded, text
            )
        else:
            class_id, confidence, hate_score = self._predict_torch(loaded, text)

        return {
            "language": language_code,
            "model": str(loaded["config"].get("name", language_code)),
            "prediction": self._get_label(
                loaded["config"], class_id, loaded["model"]
            ),
            "confidence": confidence,
            "hate_score": hate_score,
        }


def main() -> None:
    """Run a small interactive command-line interface."""
    manager = HateSpeechModelManager()
    print("Multilingual Hate Speech Detection (type 'exit' to quit)")
    while True:
        text = input("Comment: ").strip()
        if text.lower() in {"exit", "quit"}:
            return
        language = input("Language [auto, EN, NL, IT, FA]: ").strip()
        try:
            result = manager.predict(
                text, None if language.lower() == "auto" else language
            )
            print(result)
        except ModelManagerError as exc:
            print(f"Prediction unavailable: {exc}")


if __name__ == "__main__":
    main()
