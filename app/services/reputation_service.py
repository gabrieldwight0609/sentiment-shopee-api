import re


def cek_reputasi_nama(nama: str) -> float:
    """
    Skor reputasi nama akun dari 0.1 sampai 1.0.
    Semakin rendah, semakin kuat indikasi nama akun generik/bot.
    """
    nama_clean = (nama or "").lower().strip()
    skor = 1.0

    if re.search(r"\d{5,}", nama_clean):
        skor -= 0.4

    if re.search(r"\d{4,}$", nama_clean):
        skor -= 0.15

    if any(word in nama_clean for word in ["user", "guest", "shopee"]):
        skor -= 0.3

    if "pembeli" in nama_clean:
        skor -= 0.12

    digit_count = sum(char.isdigit() for char in nama_clean)
    if nama_clean and (digit_count / len(nama_clean)) > 0.4:
        skor -= 0.2

    return max(0.1, skor)
