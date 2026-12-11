import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib

from model_manager import (
    HateSpeechModelManager,
    LanguageDetectionError,
    ModelFileNotFoundError,
    ModelNotConfiguredError,
    UnsupportedLanguageError,
)


class HateSpeechModelManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manager = HateSpeechModelManager()

    def test_detects_each_supported_language(self):
        samples = {
            "EN": "Everyone deserves equal rights and respect, regardless of who they are.",
            "NL": "Iedereen verdient gelijke rechten en respect, ongeacht wie je bent.",
            "IT": "Ogni persona merita uguali diritti e rispetto, indipendentemente da chi sia.",
        }
        for expected, text in samples.items():
            with self.subTest(language=expected):
                self.assertEqual(self.manager.resolve_language(text), expected)

    def test_english_joblib_returns_standard_result(self):
        text = "Everyone deserves equal rights and respect, regardless of who they are."
        result = self.manager.predict(text)
        self.assertEqual(
            set(result),
            {"language", "model", "prediction", "confidence", "hate_score"},
        )
        self.assertEqual(result["language"], "EN")
        self.assertEqual(result["model"], "English Hate Speech Model")
        self.assertIn(result["prediction"], {"no", "yes_explicit", "yes_implicit"})
        self.assertIsInstance(result["confidence"], float)
        self.assertIsInstance(result["hate_score"], float)
        self.assertGreaterEqual(result["hate_score"], 0.0)
        self.assertLessEqual(result["hate_score"], 1.0)
        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "english"
            / "model_ENG_3class.joblib"
        )
        english_model = joblib.load(model_path)
        cleaned_text = self.manager._clean_english(text)
        class_id = int(english_model.predict([cleaned_text])[0])
        expected = {0: "no", 1: "yes_explicit", 2: "yes_implicit"}[class_id]
        self.assertEqual(result["prediction"], expected)
        probabilities = english_model.predict_proba([cleaned_text])[0]
        classes = list(english_model.classes_)
        self.assertAlmostEqual(
            result["hate_score"],
            float(probabilities[classes.index(1)] + probabilities[classes.index(2)]),
        )

    def test_manual_language_skips_detection(self):
        with patch.object(
            self.manager, "_detect_language", side_effect=AssertionError("detected")
        ):
            result = self.manager.predict("This is an English comment.", language="en")
        self.assertEqual(result["language"], "EN")

    def test_dutch_preprocessing_normalizes_whitespace_only(self):
        self.assertEqual(
            self.manager._clean_dutch("  Iedereen \n verdient   respect!  "),
            "Iedereen verdient respect!",
        )

    def test_torch_hate_score_sums_all_hate_class_probabilities(self):
        import torch

        class FakeTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[1]], dtype=torch.long)}

        class FakeModel:
            def __call__(self, input_ids):
                logits = torch.log(
                    torch.tensor([[0.2, 0.3, 0.5]], device=input_ids.device)
                )
                return {"logits": logits}

        loaded = {
            "config": {
                "preprocessor": "dutch",
                "max_length": 128,
                "hate_class_ids": [1, 2],
            },
            "tokenizer": FakeTokenizer(),
            "model": FakeModel(),
            "device": torch.device("cpu"),
        }

        class_id, confidence, hate_score = self.manager._predict_torch(
            loaded, "Geen haat."
        )

        self.assertEqual(class_id, 2)
        self.assertAlmostEqual(confidence, 0.5)
        self.assertAlmostEqual(hate_score, 0.8)

    def test_farsi_classifier_uses_e5_embeddings_and_returns_hate_score(self):
        import torch

        class FakeTokenizer:
            def __call__(self, texts, **kwargs):
                self.texts = texts
                self.options = kwargs
                return {
                    "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                }

        class FakeEncoder:
            def __call__(self, **kwargs):
                input_ids = kwargs["input_ids"]
                return SimpleNamespace(
                    last_hidden_state=torch.tensor(
                        [[[3.0, 4.0], [1.0, 2.0]]], device=input_ids.device
                    )
                )

        class FakeClassifier:
            classes_ = [0, 1, 2]

            def predict(self, features):
                self.features = features
                return [2]

            def predict_proba(self, features):
                self.features = features
                return [[0.2, 0.3, 0.5]]

        tokenizer = FakeTokenizer()
        classifier = FakeClassifier()
        manager = HateSpeechModelManager()
        manager._loaded_models["FA"] = {
            "config": {
                "name": "Farsi E5 Test Model",
                "labels": {0: "no", 1: "yes_explicit", 2: "yes_implicit"},
                "hate_class_ids": [1, 2],
                "preprocessor": "src.persian_text:normalize_persian",
            },
            "type": "e5_classifier",
            "metadata": {"prefix": "passage: ", "max_length": 128},
            "model": classifier,
            "tokenizer": tokenizer,
            "encoder": FakeEncoder(),
            "device": torch.device("cpu"),
        }

        result = manager.predict("  سلام ي  ", language="FA")

        self.assertEqual(tokenizer.texts, ["passage: سلام ی"])
        self.assertEqual(tokenizer.options["max_length"], 128)
        self.assertAlmostEqual(classifier.features[0][0], 2 / (13**0.5))
        self.assertAlmostEqual(classifier.features[0][1], 3 / (13**0.5))
        self.assertEqual(result["prediction"], "yes_implicit")
        self.assertEqual(result["confidence"], 0.5)
        self.assertAlmostEqual(result["hate_score"], 0.8)

    def test_pkl_pipeline_loads_and_is_cached(self):
        project_root = Path(__file__).resolve().parents[1]
        pkl_path = project_root / "models" / "english" / "model_ENG.pkl"
        manager = HateSpeechModelManager(
            {
                "EN": {
                    "name": "English PKL Pipeline",
                    "type": "sklearn_pipeline",
                    "path": str(pkl_path),
                    "preprocessor": "english",
                    "labels": {0: "Not Hate Speech", 1: "Hate Speech"},
                }
            }
        )
        self.assertFalse(manager._loaded_models)
        result = manager.predict("Short manually selected text.", "EN")
        self.assertEqual(result["model"], "English PKL Pipeline")
        loaded_model = manager._loaded_models["EN"]["model"]
        manager.predict("Another manually selected text.", "EN")
        self.assertIs(manager._loaded_models["EN"]["model"], loaded_model)

    def test_other_languages_are_detected_but_report_missing_models(self):
        samples = {
            "IT": "Ogni persona merita uguali diritti e rispetto, indipendentemente da chi sia.",
        }
        for expected, text in samples.items():
            with self.subTest(language=expected):
                with self.assertRaises(ModelNotConfiguredError) as error:
                    self.manager.predict(text)
                self.assertIn(expected, str(error.exception))

    def test_short_text_requests_manual_language(self):
        with self.assertRaises(LanguageDetectionError):
            self.manager.resolve_language("Hi!")

    def test_mixed_language_text_requests_manual_language(self):
        mixed = (
            "Everyone deserves respect and equal rights. "
            "Ogni persona merita rispetto e diritti uguali."
        )
        with self.assertRaises(LanguageDetectionError):
            self.manager.resolve_language(mixed)

    def test_unavailable_model_file_has_actionable_error(self):
        manager = HateSpeechModelManager(
            {
                "EN": {
                    "name": "Missing test model",
                    "type": "sklearn_pipeline",
                    "path": "models/does-not-exist.joblib",
                    "labels": {0: "Not Hate Speech", 1: "Hate Speech"},
                }
            }
        )
        with self.assertRaises(ModelFileNotFoundError) as error:
            manager.predict(
                "A comment long enough for manual language selection.", "EN"
            )
        self.assertIn("does-not-exist.joblib", str(error.exception))

    def test_unsupported_language_has_clear_error(self):
        with self.assertRaises(UnsupportedLanguageError):
            self.manager.resolve_language(
                "This is a sufficiently long English sample for a test.", "ES"
            )


if __name__ == "__main__":
    unittest.main()
