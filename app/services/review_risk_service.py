from dataclasses import asdict, dataclass
from datetime import datetime
import re

from app.schemas.prediction import ManualReviewInput
from app.services import prediction_service
from app.services.reputation_service import cek_reputasi_nama


@dataclass(frozen=True)
class ManualReviewAnalysis:
    kesimpulan: str
    label_tampilan: str
    display_class: str
    sinkronisasi_status: str
    text_authenticity_score: float
    skor: float
    score_asli: float
    anomaly_score: float
    sentiment_score: float
    rating_score: float | None
    mismatch_score: float
    metadata_risk: float
    reviewer_score: float | None
    jumlah_kata_final: int
    rating: int | None
    kategori_produk: str | None
    flags: list[str]
    signals: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


_PROMO_PATTERNS = (
    "recommended",
    "rekomended",
    "mantap",
    "bagus banget",
    "sangat bagus",
    "worth it",
    "ori",
    "top",
)

_CONTEXT_RISK_PATTERNS = {
    "akun baru": 0.18,
    "hanya 1 review": 0.16,
    "baru daftar": 0.14,
    "review pertama": 0.12,
    "akun fresh": 0.18,
}

_NEGATIVE_PATTERNS = {
    "kecewa": 0.35,
    "parah": 0.35,
    "jelek": 0.3,
    "buruk": 0.3,
    "kurang puas": 0.28,
    "kurang rapi": 0.24,
    "lebih sempit": 0.26,
    "tidak sesuai harapan": 0.3,
    "pecah": 0.45,
    "rusak": 0.45,
    "gak bisa": 0.4,
    "ga bisa": 0.4,
    "tidak bisa": 0.35,
    "ga ada respon": 0.35,
    "gak ada respon": 0.35,
    "kapok": 0.45,
    "mending cari toko lain": 0.5,
    "jangan beli": 0.5,
    "tidak sesuai": 0.35,
    "ampas": 0.4,
    "mengecewakan": 0.4,
}

_BLACK_CAMPAIGN_PATTERNS = {
    "toko sebelah": 0.45,
    "merk x": 0.45,
    "mending beli di": 0.48,
    "boikot": 0.50,
    "penipu": 0.45,
    "tiruan": 0.40,
    "palsu": 0.35,
    "jangan sampai kalian nyesel": 0.45,
}

_POSITIVE_PATTERNS = {
    "bagus": 0.18,
    "mantap": 0.22,
    "recommended": 0.22,
    "rekomended": 0.22,
    "puas": 0.2,
    "puas sekali": 0.24,
    "nyaman": 0.18,
    "sesuai deskripsi": 0.24,
    "packing aman": 0.16,
    "pengiriman cepat": 0.18,
    "cepat": 0.1,
    "aman": 0.1,
    "overall": 0.08,
    "ori": 0.18,
    "terbaik": 0.22,
    "juara": 0.18,
}

_MODERN_SLANG_PATTERNS = {
    "jujurly": 0.15,
    "worth it parah": 0.25,
    "gercep": 0.15,
    "gila sih": 0.20,
    "unboxing": 0.10,
    "gais": 0.12,
    "fix": 0.15,
}

_OVERPRAISE_PATTERNS = {
    "terbaik abad ini": 0.45,
    "juara dunia": 0.35,
    "paling jujur": 0.28,
    "langsung borong": 0.4,
    "borong di sini aja": 0.42,
    "cuma toko ini": 0.35,
    "gila sih": 0.18,
    "super banget": 0.28,
    "the best": 0.28,
    "wajib beli": 0.35,
}

_BUZZER_COORDINATION_PATTERNS = {
    "instruksi": 0.40,
    "satu komando": 0.45,
    "sesuai instruksi": 0.48,
    "grup": 0.30,
    "ramaikan": 0.35,
    "dukung terus": 0.35,
}

_CALL_TO_ACTION_PATTERNS = {
    "jangan ada yang beli": 0.45,
    "jangan beli di sini": 0.45,
    "tolong jangan": 0.28,
    "viralkan": 0.40,
    "sebarkan": 0.36,
    "ayo report": 0.48,
    "report toko ini": 0.45,
    "hindari toko ini": 0.42,
    "jangan percaya": 0.38,
    "biar orang lain": 0.24,
    "teman teman": 0.18,
    "teman-teman": 0.18,
    "jangan sampai ketipu": 0.34,
    "pokoknya jangan beli": 0.42,
    "jangan beli": 0.38,
}

_REPUTATION_ATTACK_PATTERNS = {
    "penipu": 0.45,
    "penipuan": 0.48,
    "modus": 0.38,
    "scam": 0.45,
    "ulasan palsu": 0.40,
    "review palsu": 0.40,
    "jangan percaya": 0.35,
    "korban": 0.22,
    "bohong": 0.32,
    "tipu": 0.30,
}

_EXPERIENCE_DETAIL_PATTERNS = {
    "barang datang": 0.16,
    "datang": 0.08,
    "charger": 0.16,
    "box": 0.12,
    "dus": 0.10,
    "penyok": 0.14,
    "pecah": 0.18,
    "rusak": 0.16,
    "seller": 0.08,
    "penjual": 0.08,
    "chat": 0.08,
    "balas": 0.08,
    "ukuran": 0.12,
    "deskripsi": 0.12,
    "lem": 0.12,
    "packing": 0.10,
    "refund": 0.14,
    "berfungsi": 0.14,
    "kurang rapi": 0.12,
    "samping": 0.08,
    "lebih sempit": 0.14,
    "bisa dipakai": 0.14,
    "kurang puas": 0.14,
}


def _normalize_rating(rating: int | None) -> float | None:
    if rating is None:
        return None
    return max(-1.0, min(1.0, (float(rating) - 3.0) / 2.0))


def _count_words(text: str) -> int:
    return len((text or "").split())


def _promo_flag(text: str) -> bool:
    lowered = (text or "").lower()
    return any(pattern in lowered for pattern in _PROMO_PATTERNS)


def _emoji_count(text: str) -> int:
    return len(re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text or ""))


def _night_review_flag(raw_date: str | None) -> bool:
    if not raw_date:
        return False

    value = raw_date.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            parsed = datetime.strptime(value, fmt)
            return parsed.hour <= 4
        except ValueError:
            continue
    return False


def _lexical_sentiment_score(text: str) -> float:
    lowered = (text or "").lower()
    positive_score = 0.0
    negative_score = 0.0

    for pattern, weight in _NEGATIVE_PATTERNS.items():
        if pattern in lowered:
            negative_score += weight

    for pattern, weight in _BLACK_CAMPAIGN_PATTERNS.items():
        if pattern in lowered:
            negative_score += weight

    for pattern, weight in _POSITIVE_PATTERNS.items():
        if pattern in lowered:
            positive_score += weight

    for pattern, weight in _MODERN_SLANG_PATTERNS.items():
        if pattern in lowered:
            positive_score += weight * 0.5

    score = positive_score - negative_score
    return max(-1.0, min(1.0, score))


def _sentiment_signal_score(
    *,
    lexical_sentiment_score: float,
    overpraise_score: float,
    call_to_action_score: float,
    reputation_attack_score: float,
    experience_detail_score: float,
    concrete_complaint_score: float,
    negative_density_score: float,
) -> float:
    score = lexical_sentiment_score

    if overpraise_score >= 0.35:
        score += min(0.25, overpraise_score * 0.35)

    if (
        experience_detail_score >= 0.24
        or concrete_complaint_score >= 0.3
        or negative_density_score >= 0.35
        or call_to_action_score >= 0.25
        or reputation_attack_score >= 0.25
    ):
        score -= min(
            0.45,
            (experience_detail_score * 0.20)
            + (concrete_complaint_score * 0.30)
            + (negative_density_score * 0.25)
            + (call_to_action_score * 0.20)
            + (reputation_attack_score * 0.20),
        )

    return max(-1.0, min(1.0, score))


def _overpraise_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _OVERPRAISE_PATTERNS.items():
        if pattern in lowered:
            score += weight
    for pattern, weight in _MODERN_SLANG_PATTERNS.items():
        if pattern in lowered:
            score += weight
    if lowered.count("!") >= 2:
        score += 0.12
    if _promo_flag(text):
        score += 0.15
    return max(0.0, min(1.0, score))


def _positive_evidence_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _POSITIVE_PATTERNS.items():
        if pattern in lowered:
            score += weight
    for pattern, weight in _OVERPRAISE_PATTERNS.items():
        if pattern in lowered:
            score += weight * 0.5
    return max(0.0, min(1.0, score))


def _coordination_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _BUZZER_COORDINATION_PATTERNS.items():
        if pattern in lowered:
            score += weight
    return max(0.0, min(1.0, score))


def _black_campaign_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _BLACK_CAMPAIGN_PATTERNS.items():
        if pattern in lowered:
            score += weight
    return max(0.0, min(1.0, score))


def _call_to_action_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _CALL_TO_ACTION_PATTERNS.items():
        if pattern in lowered:
            score += weight
    return max(0.0, min(1.0, score))


def _reputation_attack_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _REPUTATION_ATTACK_PATTERNS.items():
        if pattern in lowered:
            score += weight
    return max(0.0, min(1.0, score))


def _experience_detail_score(text: str) -> float:
    lowered = (text or "").lower()
    score = 0.0
    for pattern, weight in _EXPERIENCE_DETAIL_PATTERNS.items():
        if pattern in lowered:
            score += weight
    return max(0.0, min(1.0, score))


def _negative_density_score(text: str) -> float:
    lowered = (text or "").lower()
    hits = 0
    for pattern in _NEGATIVE_PATTERNS:
        if pattern in lowered:
            hits += 1
    for pattern in _BLACK_CAMPAIGN_PATTERNS:
        if pattern in lowered:
            hits += 1
    word_count = max(_count_words(text), 1)
    density = hits / max(word_count / 6.0, 1.0)
    return max(0.0, min(1.0, density))


def _concrete_complaint_score(text: str) -> float:
    lowered = (text or "").lower()
    score = _experience_detail_score(text) * 0.8
    concrete_markers = (
        "saya",
        "datang",
        "ukuran",
        "deskripsi",
        "chat",
        "balas",
        "kurang",
        "masih bisa",
        "tidak berfungsi",
        "lebih",
    )
    for marker in concrete_markers:
        if marker in lowered:
            score += 0.05
    if any(char.isdigit() for char in lowered):
        score += 0.05
    return max(0.0, min(1.0, score))


def analyze_review_data(
    *,
    teks_ulasan: str,
    rating: int | None = None,
    kategori_produk: str | None = None,
    jumlah_kata: int | None = None,
    tanggal_review: str | None = None,
    konteks_tambahan: str | None = None,
    nama_reviewer: str | None = None,
) -> ManualReviewAnalysis:
    model_prediction = prediction_service.predict_text(teks_ulasan)
    text_authenticity = float(model_prediction.probability_asli)
    text_fraud_risk = 1.0 - text_authenticity
    lexical_sentiment_score = _lexical_sentiment_score(teks_ulasan)
    overpraise_score = _overpraise_score(teks_ulasan)
    positive_evidence_score = _positive_evidence_score(teks_ulasan)
    coordination_score = _coordination_score(teks_ulasan)
    black_campaign_score = _black_campaign_score(teks_ulasan)
    call_to_action_score = _call_to_action_score(teks_ulasan)
    reputation_attack_score = _reputation_attack_score(teks_ulasan)
    experience_detail_score = _experience_detail_score(teks_ulasan)
    negative_density_score = _negative_density_score(teks_ulasan)
    concrete_complaint_score = _concrete_complaint_score(teks_ulasan)
    text_sentiment_score = _sentiment_signal_score(
        lexical_sentiment_score=lexical_sentiment_score,
        overpraise_score=overpraise_score,
        call_to_action_score=call_to_action_score,
        reputation_attack_score=reputation_attack_score,
        experience_detail_score=experience_detail_score,
        concrete_complaint_score=concrete_complaint_score,
        negative_density_score=negative_density_score,
    )

    rating_score = _normalize_rating(rating)
    mismatch_score = (
        abs(text_sentiment_score - rating_score) / 2.0 if rating_score is not None else 0.0
    )

    jumlah_kata_final = jumlah_kata or _count_words(teks_ulasan)
    metadata_risk = 0.0
    flags: list[str] = []
    signals: list[str] = []

    if rating in {1, 5}:
        metadata_risk += 0.08
        signals.append(f"RATING EKSTREM: {rating} bintang")

    if jumlah_kata_final < 6:
        metadata_risk += 0.12
        flags.append("REVIEW SANGAT PENDEK")
    elif jumlah_kata_final < 12:
        metadata_risk += 0.06
        flags.append("REVIEW PENDEK")

    if _promo_flag(teks_ulasan):
        metadata_risk += 0.08
        flags.append("BAHASA TERLALU PROMOSIONAL")

    if coordination_score >= 0.35:
        metadata_risk += 0.2
        flags.append("INDIKASI KOORDINASI BUZZER")

    if black_campaign_score >= 0.4:
        metadata_risk += 0.22
        flags.append("INDIKASI BLACK CAMPAIGN")

    if call_to_action_score >= 0.35:
        metadata_risk += 0.24
        flags.append("AJAKAN MASSA / KAMPANYE")

    if reputation_attack_score >= 0.35:
        metadata_risk += 0.22
        flags.append("SERANGAN REPUTASI")

    if negative_density_score >= 0.45 and experience_detail_score < 0.18:
        metadata_risk += 0.18
        flags.append("NEGATIVITAS EKSTREM MINIM DETAIL")

    if experience_detail_score >= 0.24:
        metadata_risk = max(0.0, metadata_risk - 0.1)
        signals.append(
            f"DETAIL PENGALAMAN KONKRET: {round(experience_detail_score * 100)}%"
        )

    if concrete_complaint_score >= 0.35:
        metadata_risk = max(0.0, metadata_risk - 0.12)
        signals.append(
            f"SKOR KELUHAN KONKRET: {round(concrete_complaint_score * 100)}%"
        )

    if _emoji_count(teks_ulasan) >= 2:
        metadata_risk += 0.05
        flags.append("EMOJI BERLEBIHAN")

    if teks_ulasan.count(":") >= 3:
        metadata_risk += 0.05
        flags.append("FORMAT LISTING REVIEW")

    reviewer_score = None
    if nama_reviewer:
        reviewer_score = cek_reputasi_nama(nama_reviewer)
        metadata_risk += max(0.0, (1.0 - reviewer_score) * 0.25)
        signals.append(f"SKOR REPUTASI NAMA: {round(reviewer_score * 100)}%")
        if "promo" in nama_reviewer.lower():
            metadata_risk += 0.18
            flags.append("NAMA REVIEWER BERNADA PROMO")

    extra_context = (konteks_tambahan or "").lower()
    for pattern, risk in _CONTEXT_RISK_PATTERNS.items():
        if pattern in extra_context:
            metadata_risk += risk
            flags.append(pattern.upper())

    if _night_review_flag(tanggal_review):
        metadata_risk += 0.05
        flags.append("WAKTU REVIEW TIDAK WAJAR")

    strong_rating_mismatch = False

    strong_positive_buzzer = False
    strong_negative_campaign = False
    strong_legit_negative_review = False

    if rating_score is not None:
        signals.append(
            f"SENTIMEN TEKS {round(text_sentiment_score, 2)} vs RATING {rating}/5"
        )
        signals.append(f"MISMATCH SENTIMEN-RATING: {round(mismatch_score * 100)}%")

        if text_sentiment_score <= -0.45 and rating >= 5:
            metadata_risk += 0.35
            flags.append("NEGATIF TAPI 5 BINTANG")
            strong_rating_mismatch = True
        elif (
            rating <= 1
            and (
                text_sentiment_score >= 0.25
                or positive_evidence_score >= 0.35
                or (text_sentiment_score >= 0.15 and positive_evidence_score >= 0.25)
            )
        ):
            metadata_risk += 0.35
            flags.append("POSITIF TAPI 1 BINTANG")
            strong_rating_mismatch = True
        elif mismatch_score >= 0.6:
            metadata_risk += 0.12
            flags.append("MISMATCH TINGGI")

        if (
            rating >= 5
            and text_sentiment_score >= 0.45
            and overpraise_score >= 0.45
        ):
            metadata_risk += 0.32
            flags.append("PROMOSI EKSTREM")
            flags.append("SINKRON POSITIF TAPI BOMBASTIS")
            strong_positive_buzzer = True

        if rating <= 1 and (
            call_to_action_score >= 0.35
            or reputation_attack_score >= 0.4
            or (black_campaign_score >= 0.4 and experience_detail_score < 0.18)
            or (
                negative_density_score >= 0.65
                and experience_detail_score < 0.18
                and concrete_complaint_score < 0.25
            )
        ):
            metadata_risk += 0.22
            flags.append("SERANGAN NEGATIF TERARAH")
            strong_negative_campaign = True

        if (
            rating <= 2
            and text_sentiment_score <= -0.25
            and concrete_complaint_score >= 0.35
            and experience_detail_score >= 0.24
            and call_to_action_score < 0.25
            and reputation_attack_score < 0.25
            and black_campaign_score < 0.25
        ):
            strong_legit_negative_review = True
            flags.append("KELUHAN ASLI DENGAN DETAIL KONKRET")
            metadata_risk = max(0.0, metadata_risk - 0.18)

    category = (kategori_produk or "").strip().lower()
    if category in {"elektronik", "fashion", "kecantikan"}:
        signals.append(f"KATEGORI PRODUK: {category}")

    metadata_risk = min(metadata_risk, 1.0)

    if overpraise_score >= 0.35:
        signals.append(f"SKOR OVER-PRAISING: {round(overpraise_score * 100)}%")
    if positive_evidence_score >= 0.25:
        signals.append(
            f"SKOR SINYAL POSITIF: {round(positive_evidence_score * 100)}%"
        )
    if coordination_score >= 0.3:
        signals.append(f"SKOR KOORDINASI BUZZER: {round(coordination_score * 100)}%")
    if black_campaign_score >= 0.3:
        signals.append(f"SKOR BLACK CAMPAIGN: {round(black_campaign_score * 100)}%")
    if call_to_action_score >= 0.25:
        signals.append(f"SKOR AJAKAN MASSA: {round(call_to_action_score * 100)}%")
    if reputation_attack_score >= 0.25:
        signals.append(
            f"SKOR SERANGAN REPUTASI: {round(reputation_attack_score * 100)}%"
        )
    if negative_density_score >= 0.35:
        signals.append(
            f"SKOR NEGATIVITAS PADAT: {round(negative_density_score * 100)}%"
        )
    if concrete_complaint_score >= 0.25:
        signals.append(
            f"SKOR KELUHAN KONKRET: {round(concrete_complaint_score * 100)}%"
        )
    if rating_score is not None and text_sentiment_score >= 0.45 and rating >= 4:
        signals.append("STATUS: SINKRON POSITIF")

    if jumlah_kata_final < 10 and overpraise_score >= 0.45:
        metadata_risk += 0.22
        flags.append("SHORT OVERPRAISE DENSITY TINGGI")

    if rating_score is None:
        anomaly_score = min(1.0, (text_fraud_risk * 0.75) + (metadata_risk * 0.25))
    else:
        anomaly_score = min(
            1.0,
            (mismatch_score * 0.45)
            + (metadata_risk * 0.30)
            + (text_fraud_risk * 0.25),
        )

    if strong_rating_mismatch:
        anomaly_score = max(anomaly_score, 0.72)
    if strong_positive_buzzer:
        anomaly_score = max(anomaly_score, 0.52)
    if strong_negative_campaign:
        anomaly_score = max(anomaly_score, 0.72)
    if strong_legit_negative_review:
        anomaly_score = min(anomaly_score, 0.26)
    if rating_score is not None and rating >= 5 and black_campaign_score >= 0.6:
        anomaly_score = max(anomaly_score, 0.82)
        flags.append("BLACK CAMPAIGN 5 BINTANG")
        signals.append("OVERRIDE: RATING 5 TIDAK KONSISTEN DENGAN BLACK CAMPAIGN")
    if (
        rating_score is not None
        and rating <= 1
        and call_to_action_score >= 0.35
        and reputation_attack_score >= 0.35
    ):
        anomaly_score = max(anomaly_score, 0.8)
        flags.append("BLACK CAMPAIGN 1 BINTANG")
        signals.append("OVERRIDE: RATING 1 DIPAKAI UNTUK KAMPANYE NEGATIF")
    if (
        rating_score is not None
        and rating <= 1
        and negative_density_score >= 0.8
        and experience_detail_score < 0.18
        and concrete_complaint_score < 0.25
    ):
        anomaly_score = max(anomaly_score, 0.74)
        flags.append("KELUHAN GENERIK TANPA DETAIL")
        signals.append("OVERRIDE: NEGATIVITAS PADAT TANPA BUKTI PENGALAMAN")

    score_asli = round(max(0.0, 1.0 - anomaly_score), 4)

    if strong_positive_buzzer:
        kesimpulan = "MENCURIGAKAN"
        label_tampilan = "BUZZER POSITIF / OVER-PRAISING"
        display_class = "suspicious"
        sinkronisasi_status = "SINKRON"
    elif strong_legit_negative_review:
        kesimpulan = "ASLI"
        label_tampilan = "REVIEW ASLI NEGATIF"
        display_class = "real"
        sinkronisasi_status = "SINKRON"
    elif strong_negative_campaign and anomaly_score >= 0.7:
        kesimpulan = "PALSU / BUZZER"
        label_tampilan = "BLACK CAMPAIGN / BUZZER NEGATIF"
        display_class = "fake"
        sinkronisasi_status = "TIDAK SINKRON"
    elif strong_negative_campaign:
        kesimpulan = "MENCURIGAKAN"
        label_tampilan = "KAMPANYE NEGATIF / PERLU TINJAU"
        display_class = "suspicious"
        sinkronisasi_status = "PERLU TINJAU"
    elif anomaly_score >= 0.7:
        kesimpulan = "PALSU / BUZZER"
        label_tampilan = "PALSU / BUZZER"
        display_class = "fake"
        sinkronisasi_status = "TIDAK SINKRON"
    elif anomaly_score >= 0.4:
        kesimpulan = "MENCURIGAKAN"
        label_tampilan = "MENCURIGAKAN"
        display_class = "suspicious"
        sinkronisasi_status = "PERLU TINJAU"
    else:
        kesimpulan = "ASLI"
        label_tampilan = "REVIEW ASLI"
        display_class = "real"
        sinkronisasi_status = "SINKRON"

    signals.insert(0, f"SKOR MODEL TEKS: {round(text_authenticity * 100, 1)}%")
    signals.insert(1, f"SENTIMEN LEKSIKAL: {round(lexical_sentiment_score, 2)}")
    if not flags:
        flags.append("TIDAK ADA ANOMALI KUAT")

    return ManualReviewAnalysis(
        kesimpulan=kesimpulan,
        label_tampilan=label_tampilan,
        display_class=display_class,
        sinkronisasi_status=sinkronisasi_status,
        text_authenticity_score=round(text_authenticity, 4),
        skor=round(score_asli * 100, 2),
        score_asli=score_asli,
        anomaly_score=round(anomaly_score, 4),
        sentiment_score=round(text_sentiment_score, 4),
        rating_score=round(rating_score, 4) if rating_score is not None else None,
        mismatch_score=round(mismatch_score, 4),
        metadata_risk=round(metadata_risk, 4),
        reviewer_score=round(reviewer_score, 4) if reviewer_score is not None else None,
        jumlah_kata_final=jumlah_kata_final,
        rating=rating,
        kategori_produk=kategori_produk,
        flags=flags,
        signals=signals,
    )


def analyze_manual_review(payload: ManualReviewInput) -> ManualReviewAnalysis:
    return analyze_review_data(
        teks_ulasan=payload.teks_ulasan,
        rating=payload.rating,
        kategori_produk=payload.kategori_produk,
        jumlah_kata=payload.jumlah_kata,
        tanggal_review=payload.tanggal_review,
        konteks_tambahan=payload.konteks_tambahan,
        nama_reviewer=payload.nama_reviewer,
    )
