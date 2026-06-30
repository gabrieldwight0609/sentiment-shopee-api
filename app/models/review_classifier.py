from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from app.core.config import settings


class ModelNotAvailableError(RuntimeError):
    """Raised when model artifacts are missing or cannot be loaded."""


@dataclass(frozen=True)
class ModelPrediction:
    sentiment: str
    confidence: float
    label: int
    probability_asli: float


class ReviewClassifier:
    def __init__(
        self,
        model_path: str = settings.model_path,
        tokenizer_path: str = settings.tokenizer_path,
        max_length: int = settings.max_length,
        threshold: float = settings.prediction_threshold,
    ) -> None:
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_length = max_length
        self.threshold = threshold
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._pad_sequences: Any | None = None

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        if not self.model_path.exists():
            raise ModelNotAvailableError(
                f"File model tidak ditemukan: {self.model_path}. "
                "Taruh model_review.h5 di folder models/ atau set MODEL_PATH."
            )

        if not self.tokenizer_path.exists():
            raise ModelNotAvailableError(
                f"File tokenizer tidak ditemukan: {self.tokenizer_path}. "
                "Taruh tokenizer.json di folder models/ atau set TOKENIZER_PATH."
            )

        try:
            import tensorflow as tf
            from tensorflow.keras.preprocessing.sequence import pad_sequences
        except Exception as exc:  # pragma: no cover - depends on local install
            raise ModelNotAvailableError(
                "TensorFlow belum tersedia. Install dependency dari requirements.txt."
            ) from exc

        self._model = tf.keras.models.load_model(self.model_path)
        with self.tokenizer_path.open(encoding="utf-8") as file:
            tokenizer_json = json.load(file)
        if not isinstance(tokenizer_json, str):
            tokenizer_json = json.dumps(tokenizer_json)
        self._tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(
            tokenizer_json
        )
        self._pad_sequences = pad_sequences

    def predict_score(self, text: str) -> float:
        self.load()

        sequences = self._tokenizer.texts_to_sequences([text])
        padded = self._pad_sequences(
            sequences,
            maxlen=self.max_length,
            padding="post",
            truncating="post",
        )
        return float(self._model.predict(padded, verbose=0)[0][0])

    def predict(self, text: str) -> ModelPrediction:
        probability_asli = self.predict_score(text)
        label = 1 if probability_asli >= self.threshold else 0
        sentiment = "ASLI" if label == 1 else "PALSU / BUZZER"
        confidence = probability_asli if label == 1 else 1 - probability_asli

        return ModelPrediction(
            sentiment=sentiment,
            confidence=round(confidence, 4),
            label=label,
            probability_asli=round(probability_asli, 4),
        )
