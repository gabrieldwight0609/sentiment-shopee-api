from fastapi import APIRouter, HTTPException

from app.models.review_classifier import ModelNotAvailableError
from app.schemas.analysis import LinkAnalysisInput, LinkAnalysisOutput
from app.services import analysis_service


router = APIRouter()


@router.post("/analyze-link", response_model=LinkAnalysisOutput)
async def analyze_link(payload: LinkAnalysisInput) -> LinkAnalysisOutput:
    try:
        return await analysis_service.analyze_shopee_link(
            url=payload.url,
            max_reviews=payload.max_reviews,
        )
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Scraper gagal berjalan: {type(exc).__name__}: {exc}",
        ) from exc
