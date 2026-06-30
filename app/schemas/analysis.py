from pydantic import BaseModel, Field


class LinkAnalysisInput(BaseModel):
    url: str = Field(..., min_length=10)
    max_reviews: int = Field(default=20, ge=1, le=100)


class ReviewAnalysisItem(BaseModel):
    nama_reviewer: str
    teks_ulasan: str
    status: str
    skor_teks_ai: float
    skor_nama: float
    skor_akhir: float
    mismatch_score: float | None = None
    metadata_risk: float | None = None
    template_risk: float | None = None
    template_group_size: int | None = None
    template_flag: str | None = None


class LinkAnalysisOutput(BaseModel):
    url_produk: str
    total_ulasan_ditemukan: int
    persentase_palsu: str
    kesimpulan_sistem: str
    rincian: list[ReviewAnalysisItem]
