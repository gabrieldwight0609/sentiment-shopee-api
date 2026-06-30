from fastapi import APIRouter, HTTPException

from app.models.review_classifier import ModelNotAvailableError
from app.schemas.prediction import (
    BatchPredictionInput,
    BatchPredictionOutput,
    PredictionOutput,
    ReviewInput,
)
from app.services import prediction_service


router = APIRouter()


@router.post("/predict", response_model=PredictionOutput)
async def predict(review: ReviewInput) -> PredictionOutput:
    try:
        return prediction_service.predict_review(review)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/predict/batch", response_model=BatchPredictionOutput)
async def predict_batch(payload: BatchPredictionInput) -> BatchPredictionOutput:
    if not payload.reviews:
        raise HTTPException(status_code=422, detail="Batch minimal berisi 1 review.")
    if len(payload.reviews) > 50:
        raise HTTPException(status_code=422, detail="Batch maksimal 50 review.")

    try:
        predictions = [
            prediction_service.predict_review(review) for review in payload.reviews
        ]
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    total_asli = sum(1 for item in predictions if item.label == 1)
    total_palsu = len(predictions) - total_asli
    return BatchPredictionOutput(
        total=len(predictions),
        total_asli=total_asli,
        total_palsu=total_palsu,
        predictions=predictions,
    )
