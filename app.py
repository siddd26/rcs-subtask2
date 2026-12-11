"""Simple HTTP API for hate-speech predictions."""

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from model_manager import (
    HateSpeechModelManager,
    LanguageDetectionError,
    ModelFileNotFoundError,
    ModelNotConfiguredError,
    UnsupportedLanguageError,
)

app = FastAPI(title="Hate Speech Detection")
model_manager = HateSpeechModelManager()


class PredictionRequest(BaseModel):
    text: str = Field(..., description="Comment text to classify.")
    language: Optional[str] = Field(
        default=None,
        description="Optional language code: EN, NL, IT, or FA.",
    )

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be blank.")
        return value


class PredictionResponse(BaseModel):
    language: str
    model: str
    prediction: str
    confidence: Optional[float] = Field(
        ..., description="Probability of the predicted class."
    )
    hate_score: Optional[float] = Field(
        ...,
        description=(
            "Probability of any hate class: the yes_explicit and yes_implicit "
            "probabilities added (English, Dutch, and Farsi)."
        ),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> dict:
    """Predict a comment's hate-speech label."""
    try:
        return model_manager.predict(request.text, language=request.language)
    except (LanguageDetectionError, UnsupportedLanguageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ModelNotConfiguredError, ModelFileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
