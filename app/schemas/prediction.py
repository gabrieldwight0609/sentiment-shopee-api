from pydantic import BaseModel, Field


class ReviewInput(BaseModel):
    text: str = Field(..., min_length=3)
    product_id: str | None = None


class ManualReviewInput(BaseModel):
    teks_ulasan: str = Field(..., min_length=3)
    rating: int | None = Field(default=None, ge=1, le=5)
    kategori_produk: str | None = Field(default=None, max_length=100)
    jumlah_kata: int | None = Field(default=None, ge=0, le=5000)
    tanggal_review: str | None = Field(default=None, max_length=50)
    konteks_tambahan: str | None = Field(default=None, max_length=500)
    nama_reviewer: str | None = Field(default=None, max_length=100)


class PredictionOutput(BaseModel):
    sentiment: str
    confidence: float
    label: int
    score_asli: float
    product_id: str | None = None


class BatchPredictionInput(BaseModel):
    reviews: list[ReviewInput] = Field(...)


class BatchPredictionOutput(BaseModel):
    total: int
    total_asli: int
    total_palsu: int
    predictions: list[PredictionOutput]
