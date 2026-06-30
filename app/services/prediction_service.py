import re

from app.models.review_classifier import ModelPrediction, ReviewClassifier


_classifier = ReviewClassifier()
_danger_keywords = (
    "penipu",
    "penipuan",
    "bodong",
    "fiktif",
    "nyangkut",
    "palsu",
    "kabur",
    "kecewa berat",
)


def _clean_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _has_danger_keyword(text: str) -> bool:
    lowered = (text or "").lower()
    return any(keyword in lowered for keyword in _danger_keywords)


def predict_text(teks_ulasan: str) -> ModelPrediction:
    if not teks_ulasan or not teks_ulasan.strip():
        return ModelPrediction(
            sentiment="ASLI",
            confidence=0.5,
            label=1,
            probability_asli=0.5,
        )

    if _has_danger_keyword(teks_ulasan):
        return ModelPrediction(
            sentiment="PALSU / BUZZER",
            confidence=0.9,
            label=0,
            probability_asli=0.1,
        )

    cleaned_text = _clean_text(teks_ulasan)
    return _classifier.predict(cleaned_text)


def predict_score(teks_ulasan: str) -> float:
    return predict_text(teks_ulasan).probability_asli
