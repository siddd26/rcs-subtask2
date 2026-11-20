import pickle
import tempfile
import unittest
from pathlib import Path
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
            "FA": "همه افراد شایسته حقوق برابر و احترام هستند، فارغ از اینکه چه کسی باشند.",
        }
        for expected, text in samples.items():
            with self.subTest(language=expected):
                self.assertEqual(self.manager.resolve_language(text), expected)

    def test_english_joblib_returns_standard_result(self):
        text = "Everyone deserves equal rights and respect, regardless of who they are."
        result = self.manager.predict(text)
        self.assertEqual(
            set(result), {"language", "model", "prediction", "confidence"}
        )
        self.assertEqual(result["language"], "EN")
        self.assertEqual(result["model"], "English Hate Speech Model")
        self.assertIn(result["prediction"], {"Not Hate Speech", "Hate Speech"})
        self.assertIsInstance(result["confidence"], float)
        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "english"
            / "english_model.joblib"
        )
        english_model = joblib.load(model_path)
        cleaned_text = self.manager._clean_english(text)
        class_id = int(english_model.predict([cleaned_text])[0])
        expected = {0: "Not Hate Speech", 1: "Hate Speech"}[class_id]
        self.assertEqual(result["prediction"], expected)

    def test_manual_language_skips_detection(self):
        with patch.object(
            self.manager, "_detect_language", side_effect=AssertionError("detected")
        ):
            result = self.manager.predict("This is an English comment.", language="en")
        self.assertEqual(result["language"], "EN")

    def test_pkl_pipeline_loads_and_is_cached(self):
        project_root = Path(__file__).resolve().parents[1]
        source_path = project_root / "models" / "english" / "english_model.joblib"
        trained_model = joblib.load(source_path)
        with tempfile.TemporaryDirectory() as directory:
            pkl_path = Path(directory) / "english_model.pkl"
            with pkl_path.open("wb") as model_file:
                pickle.dump(trained_model, model_file)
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
            "NL": "Iedereen verdient gelijke rechten en respect, ongeacht wie je bent.",
            "IT": "Ogni persona merita uguali diritti e rispetto, indipendentemente da chi sia.",
            "FA": "همه افراد شایسته حقوق برابر و احترام هستند، فارغ از اینکه چه کسی باشند.",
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
