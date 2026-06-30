from fastapi import APIRouter, HTTPException

from app.models.review_classifier import ModelNotAvailableError
from app.schemas.analysis import LinkAnalysisInput
from app.schemas.prediction import ManualReviewInput
from app.services import analysis_service
from app.services.review_risk_service import analyze_manual_review


router = APIRouter()


@router.post("/analisis-manual")
async def prediksi_manual(payload: ManualReviewInput) -> dict:
    try:
        result = analyze_manual_review(payload)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return result.to_dict()


@router.post("/analisis-link")
async def prediksi_link(payload: LinkAnalysisInput) -> dict:
    try:
        result = await analysis_service.analyze_shopee_link(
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

    return {
        "url_produk": result.url_produk,
        "total_ulasan_ditemukan": result.total_ulasan_ditemukan,
        "persentase_palsu": result.persentase_palsu,
        "kesimpulan_sistem": result.kesimpulan_sistem,
        "rincian": [item.dict() for item in result.rincian],
    }
