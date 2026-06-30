import re
from collections import Counter

from app.schemas.analysis import LinkAnalysisOutput, ReviewAnalysisItem
from app.services.review_risk_service import analyze_review_data
from app.services.shopee_scraper import scrape_shopee_reviews


def _display_text_score(
    *, base_score: float, metadata_risk: float, mismatch_score: float, word_count: int
) -> float:
    penalty = (metadata_risk * 0.18) + (mismatch_score * 0.14)
    if word_count < 10:
        penalty += 0.03
    elif word_count < 18:
        penalty += 0.015
    return max(0.0, min(base_score - penalty, 0.999))


def _display_name_score(score: float) -> float:
    return max(0.0, min(score, 0.999))


def _normalize_review_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize_for_similarity(text: str) -> list[str]:
    normalized = _normalize_review_text(text)
    return [token for token in normalized.split() if len(token) >= 3]


def _jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _build_template_signals(reviews: list[dict]) -> list[dict]:
    normalized_texts = [_normalize_review_text(item.get("teks_ulasan", "")) for item in reviews]
    token_lists = [_tokenize_for_similarity(item.get("teks_ulasan", "")) for item in reviews]
    exact_counts = Counter(
        text
        for text, tokens in zip(normalized_texts, token_lists)
        if text and len(tokens) >= 5
    )

    signals = [
        {
            "template_risk": 0.0,
            "template_group_size": 1,
            "template_flag": None,
        }
        for _ in reviews
    ]

    for index, (normalized_text, tokens) in enumerate(zip(normalized_texts, token_lists)):
        exact_group_size = exact_counts.get(normalized_text, 1)
        if exact_group_size >= 2 and len(tokens) >= 5:
            signals[index]["template_risk"] = max(
                signals[index]["template_risk"],
                min(1.0, 0.45 + ((exact_group_size - 2) * 0.15)),
            )
            signals[index]["template_group_size"] = max(
                signals[index]["template_group_size"], exact_group_size
            )
            signals[index]["template_flag"] = "EXACT_DUPLICATE"

    for left in range(len(reviews)):
        left_tokens = token_lists[left]
        if len(left_tokens) < 6:
            continue

        for right in range(left + 1, len(reviews)):
            right_tokens = token_lists[right]
            if len(right_tokens) < 6:
                continue

            left_rating = reviews[left].get("rating")
            right_rating = reviews[right].get("rating")
            if left_rating is not None and right_rating is not None and left_rating != right_rating:
                continue

            similarity = _jaccard_similarity(left_tokens, right_tokens)
            if similarity < 0.82:
                continue

            if abs(len(left_tokens) - len(right_tokens)) > 3:
                continue

            for idx in (left, right):
                signals[idx]["template_risk"] = max(signals[idx]["template_risk"], 0.32)
                signals[idx]["template_group_size"] = max(
                    signals[idx]["template_group_size"], 2
                )
                if signals[idx]["template_flag"] != "EXACT_DUPLICATE":
                    signals[idx]["template_flag"] = "NEAR_DUPLICATE"

    return signals


def _apply_template_signal(*, analysis, template_signal: dict) -> dict:
    template_risk = float(template_signal["template_risk"])
    template_group_size = int(template_signal["template_group_size"])
    template_flag = template_signal["template_flag"]

    anomaly_score = float(analysis.anomaly_score)
    metadata_risk = float(analysis.metadata_risk)
    score_asli = float(analysis.score_asli)
    label_tampilan = analysis.label_tampilan
    display_class = analysis.display_class

    if template_risk > 0:
        metadata_risk = min(1.0, metadata_risk + (template_risk * 0.55))
        anomaly_score = min(1.0, anomaly_score + (template_risk * 0.50))
        score_asli = max(0.0, 1.0 - anomaly_score)

        if template_risk >= 0.45:
            label_tampilan = "TEMPLATE REVIEW / INDIKASI BUZZER"
            display_class = "fake"
        elif display_class == "real":
            label_tampilan = "MENCURIGAKAN / TEMPLATE MIRIP"
            display_class = "suspicious"

    return {
        "template_risk": round(template_risk, 4),
        "template_group_size": template_group_size,
        "template_flag": template_flag,
        "anomaly_score": round(anomaly_score, 4),
        "metadata_risk": round(metadata_risk, 4),
        "score_asli": round(score_asli, 4),
        "label_tampilan": label_tampilan,
        "display_class": display_class,
    }


async def analyze_shopee_link(url: str, max_reviews: int = 20) -> LinkAnalysisOutput:
    reviews = await scrape_shopee_reviews(url=url, max_reviews=max_reviews)

    if not reviews:
        raise ValueError("Robot menemukan 0 ulasan. Coba produk lain atau ulangi nanti.")

    template_signals = _build_template_signals(reviews)
    rincian: list[ReviewAnalysisItem] = []
    total_palsu = 0

    for item, template_signal in zip(reviews, template_signals):
        nama_akun = item.get("nama_akun", "User_Shopee")
        teks_ulasan = item.get("teks_ulasan", "")

        analysis = analyze_review_data(
            teks_ulasan=teks_ulasan,
            rating=item.get("rating"),
            tanggal_review=item.get("tanggal_review"),
            nama_reviewer=nama_akun,
        )
        adjusted = _apply_template_signal(
            analysis=analysis,
            template_signal=template_signal,
        )

        if adjusted["display_class"] == "fake":
            total_palsu += 1

        rincian.append(
            ReviewAnalysisItem(
                nama_reviewer=nama_akun,
                teks_ulasan=teks_ulasan,
                status=adjusted["label_tampilan"],
                skor_teks_ai=round(
                    _display_text_score(
                        base_score=analysis.text_authenticity_score,
                        metadata_risk=adjusted["metadata_risk"],
                        mismatch_score=analysis.mismatch_score,
                        word_count=analysis.jumlah_kata_final,
                    ),
                    4,
                ),
                skor_nama=round(
                    _display_name_score(
                        analysis.reviewer_score if analysis.reviewer_score is not None else 1.0
                    ),
                    4,
                ),
                skor_akhir=round(adjusted["score_asli"], 2),
                mismatch_score=round(analysis.mismatch_score, 2),
                metadata_risk=round(adjusted["metadata_risk"], 2),
                template_risk=round(adjusted["template_risk"], 2),
                template_group_size=adjusted["template_group_size"],
                template_flag=adjusted["template_flag"],
            )
        )

    persentase_palsu = round((total_palsu / len(reviews)) * 100, 2)
    kesimpulan = "AMAN" if persentase_palsu < 40 else "HATI-HATI! DIDOMINASI BUZZER & BOT"

    return LinkAnalysisOutput(
        url_produk=url,
        total_ulasan_ditemukan=len(reviews),
        persentase_palsu=f"{persentase_palsu}%",
        kesimpulan_sistem=kesimpulan,
        rincian=rincian,
    )
