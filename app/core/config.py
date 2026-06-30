from dataclasses import dataclass
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model_review.h5"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer.json"
DEFAULT_TRAINING_METADATA_PATH = PROJECT_ROOT / "models" / "training_metadata.json"


def _read_training_metadata() -> dict:
    metadata_path = Path(
        os.getenv("TRAINING_METADATA_PATH", str(DEFAULT_TRAINING_METADATA_PATH))
    )
    if not metadata_path.exists():
        return {}

    try:
        with metadata_path.open(encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}

    return data if isinstance(data, dict) else {}


_training_metadata = _read_training_metadata()


@dataclass(frozen=True)
class Settings:
    app_name: str = "Shopee Review Authenticity API"
    app_version: str = "1.0.0"
    model_path: str = os.getenv(
        "MODEL_PATH", str(DEFAULT_MODEL_PATH)
    )
    tokenizer_path: str = os.getenv(
        "TOKENIZER_PATH", str(DEFAULT_TOKENIZER_PATH)
    )
    training_metadata_path: str = os.getenv(
        "TRAINING_METADATA_PATH", str(DEFAULT_TRAINING_METADATA_PATH)
    )
    max_length: int = int(
        os.getenv("MAX_LENGTH", str(_training_metadata.get("max_length", 50)))
    )
    prediction_threshold: float = float(
        os.getenv(
            "PREDICTION_THRESHOLD",
            str(_training_metadata.get("prediction_threshold", 0.5)),
        )
    )
    rapidapi_key: str = os.getenv(
        "RAPIDAPI_KEY",
        "eda0b64a56msh0c19860b230b382p111267jsn343bedd00444",
    )
    rapidapi_host: str = os.getenv(
        "RAPIDAPI_HOST", "shopee-scraper1.p.rapidapi.com"
    )
    rapidapi_url: str = os.getenv("RAPIDAPI_URL", "https://shopee-scraper1.p.rapidapi.com/")
    allowed_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
        if origin.strip()
    )


settings = Settings()
