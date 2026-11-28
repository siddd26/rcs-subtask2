import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from model_manager import HateSpeechModelManager


class HateSpeechApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_auto_detects_and_predicts_with_english_model(self):
        response = self.client.post(
            "/predict",
            json={
                "text": "Everyone deserves equal rights and respect, regardless of who they are."
            },
        )
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(
            set(result), {"language", "model", "prediction", "confidence"}
        )
        self.assertEqual(result["language"], "EN")
        self.assertEqual(result["model"], "English Hate Speech Model")
        self.assertIn(result["prediction"], {"Not Hate Speech", "Hate Speech"})
        self.assertIsInstance(result["confidence"], float)

    def test_manual_language_selection_accepts_short_text(self):
        response = self.client.post(
            "/predict", json={"text": "Hi", "language": "EN"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["language"], "EN")

    def test_missing_language_model_returns_service_unavailable(self):
        response = self.client.post(
            "/predict",
            json={
                "text": "Iedereen verdient gelijke rechten en respect.",
                "language": "NL",
            },
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn(
            "No Dutch (NL) model is integrated yet", response.json()["detail"]
        )

    def test_missing_model_file_returns_actionable_service_unavailable(self):
        manager = HateSpeechModelManager(
            {
                "EN": {
                    "name": "Missing test model",
                    "type": "sklearn_pipeline",
                    "path": "models/missing-test-model.joblib",
                    "labels": {0: "Not Hate Speech", 1: "Hate Speech"},
                }
            }
        )
        with patch("app.model_manager", manager):
            response = self.client.post(
                "/predict", json={"text": "Short text", "language": "EN"}
            )

        self.assertEqual(response.status_code, 503)
        detail = response.json()["detail"]
        self.assertIn("model was not found", detail)
        self.assertIn("Check the language model configuration", detail)

    def test_short_automatic_detection_requests_manual_code(self):
        response = self.client.post("/predict", json={"text": "Hi"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("too short", response.json()["detail"])

    def test_blank_text_is_rejected_by_request_validation(self):
        response = self.client.post("/predict", json={"text": "   "})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
