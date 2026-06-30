from datetime import datetime, timezone
import re

import httpx

from app.core.config import settings


def _extract_shop_item_ids(url: str) -> tuple[str, str] | None:
    patterns = [
        r"i\.(\d+)\.(\d+)",
        r"\.(\d+)\.(\d+)(?:\?|$)",
        r"product/(\d+)/(\d+)",
        r"shopid=(\d+).*itemid=(\d+)",
        r"itemid=(\d+).*shopid=(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            first, second = match.group(1), match.group(2)
            if pattern.startswith("itemid"):
                return second, first
            return first, second
    return None


async def scrape_shopee_reviews(url: str, max_reviews: int = 20) -> list[dict]:
    ids = _extract_shop_item_ids(url)
    if not ids:
        raise ValueError("Gagal menemukan Shop ID dan Item ID dari link tersebut.")

    shop_id, item_id = ids
    target_shopee_url = (
        "https://shopee.co.id/api/v2/item/get_ratings"
        f"?itemid={item_id}&shopid={shop_id}&offset=0&limit={max_reviews}&type=0&filter=0"
    )

    headers = {
        "content-type": "application/json",
        "x-rapidapi-host": settings.rapidapi_host,
        "x-rapidapi-key": settings.rapidapi_key,
    }
    payload = {"url": target_shopee_url}
    daftar_ulasan: list[dict] = []

    try:
        print("[SCRAPER] Meminta RapidAPI untuk mengambil ulasan Shopee...")
        async with httpx.AsyncClient(follow_redirects=True) as client:
            response = await client.post(
                settings.rapidapi_url,
                json=payload,
                headers=headers,
                timeout=20.0,
            )

        if response.status_code != 200:
            snippet = response.text[:300].strip()
            raise RuntimeError(
                f"RapidAPI mengembalikan status {response.status_code}. Respons: {snippet or 'kosong'}"
            )

        data_json = response.json()
        raw_reviews = data_json.get("data", {}).get("ratings", [])
        if not raw_reviews and "ratings" in data_json:
            raw_reviews = data_json["ratings"]

        if not isinstance(raw_reviews, list):
            raise RuntimeError(
                "RapidAPI berhasil dipanggil, tetapi format data ulasan tidak sesuai."
            )

        for item in raw_reviews:
            nama = item.get("author_username", "Anonim")
            teks = item.get("comment", "")
            if not teks or not teks.strip():
                continue

            rating = item.get("rating_star")
            if rating is None:
                rating = item.get("rating")

            tanggal_review = None
            ctime = item.get("ctime")
            if isinstance(ctime, (int, float)):
                tanggal_review = datetime.fromtimestamp(
                    ctime, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S")

            daftar_ulasan.append(
                {
                    "nama_akun": nama.strip(),
                    "teks_ulasan": teks.strip(),
                    "rating": int(rating) if rating is not None else None,
                    "tanggal_review": tanggal_review,
                }
            )

        print(f"[SCRAPER] Berhasil mengambil {len(daftar_ulasan)} ulasan.")

    except httpx.TimeoutException as exc:
        print(f"[SCRAPER] RapidAPI timeout: {exc!r}")
        raise RuntimeError(
            "RapidAPI timeout. Server pihak ketiga terlalu lama merespons."
        ) from exc
    except httpx.HTTPError as exc:
        print(f"[SCRAPER] HTTP error RapidAPI: {exc!r}")
        raise RuntimeError(f"Gagal menghubungi RapidAPI: {exc!r}") from exc
    except Exception as exc:
        print(f"[SCRAPER] Gagal memanggil API pihak ketiga: {exc!r}")
        raise

    return daftar_ulasan[:max_reviews]
