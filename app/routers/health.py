from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter

from app.core.config import settings


router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    model_path = Path(settings.model_path)
    tokenizer_path = Path(settings.tokenizer_path)
    metadata_path = Path(settings.training_metadata_path)

    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_ready": model_path.exists() and tokenizer_path.exists(),
        "model_path": str(model_path),
        "tokenizer_path": str(tokenizer_path),
        "training_metadata_path": str(metadata_path),
        "max_length": settings.max_length,
        "prediction_threshold": settings.prediction_threshold,
    }
