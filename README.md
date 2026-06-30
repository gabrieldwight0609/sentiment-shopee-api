# Shopee Review Authenticity API

API FastAPI untuk memprediksi keaslian ulasan manual dan menganalisis ulasan dari link produk Shopee.

## Struktur

```text
sentiment-shopee-api/
├── app/
│   ├── main.py
│   ├── models/
│   ├── routers/
│   ├── schemas/
│   └── services/
├── frontend/
│   └── index.html
├── notebooks/
│   └── NLP.ipynb
├── models/
├── tests/
├── Dockerfile
└── docker-compose.yml
```

## File Model

Taruh artefak model di:

```text
models/model_review.h5
models/tokenizer.json
```

Atau set environment variable:

```bash
MODEL_PATH=/path/model_review.h5
TOKENIZER_PATH=/path/tokenizer.json
```

Kalau file model belum ada, buat dari dataset:

```bash
python train_model.py
```

Default script akan membaca:

```text
D:\fake reviews dataset.csv
```

Lalu menghasilkan:

```text
models/model_review.h5
models/tokenizer.json
models/training_metadata.json
```

Backend akan otomatis membaca `models/training_metadata.json` untuk memakai
`max_length` dan `prediction_threshold` terbaik dari hasil training terakhir.
Jadi setelah training selesai, kamu tidak perlu mengganti `model_review.h5`
atau nilai `MAX_LENGTH` secara manual lagi.

Script ini sekarang memakai split default:

```text
70% train
15% validation
15% test
```

Kalau ingin membandingkan beberapa nilai `max_length` otomatis dan memilih yang terbaik
dalam sekali jalan:

```bash
python train_model.py --compare-max-lengths 32 50 64 80 100 128
```

Hasil perbandingan akan disimpan di:

```text
models/max_length_comparison.json
```

Jika ingin eksperimen model yang lebih kuat untuk bahasa Indonesia, tersedia juga:

```bash
pip install -r requirements-indobert.txt
python train_indobert.py
```

Output IndoBERT akan disimpan di:

```text
models/indobert-review-authenticity/export/
models/indobert-review-authenticity/training_metadata.json
```

## Install Lokal

```bash
pip install -r requirements.txt
python -m playwright install chromium
python -m uvicorn app.main:app --reload --port 8000
```

Swagger UI tersedia di:

```text
http://127.0.0.1:8000/docs
```

Frontend TruthLens tersedia di:

```text
http://127.0.0.1:8000/frontend/
```

Untuk memastikan backend sudah membaca model terbaru, cek:

```text
http://127.0.0.1:8000/health
```

Response `health` sekarang menampilkan `model_ready`, `model_path`,
`tokenizer_path`, dan `max_length` yang sedang dipakai backend.

## Endpoint

```text
GET  /
GET  /health
POST /api/v1/predict
POST /api/v1/predict/batch
POST /api/v1/analyze-link
POST /analisis-manual
POST /analisis-link
```

## Notebook

Notebook asli disimpan di:

```text
notebooks/NLP.ipynb
```

Cell export terakhir sudah diarahkan agar menyimpan model ke:

```text
models/model_review.h5
models/tokenizer.json
```

Notebook ini bersifat eksperimen. Pipeline training final yang dipakai aplikasi
tetap mengikuti `train_model.py`. Untuk eksperimen GPU/Kaggle dengan model
transformer, gunakan `train_indobert.py`.

Contoh manual:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Barang bagus sekali\"}"
```

Contoh link Shopee:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze-link ^
  -H "Content-Type: application/json" ^
  -d "{\"url\":\"https://shopee.co.id/produk-i.123.456\",\"max_reviews\":20}"
```

## Docker

```bash
docker compose up --build
```

Mode development dengan reload:

```bash
docker compose --profile dev up --build api-dev
```

## Testing

```bash
pytest tests/ -v
```

## Deploy ke Render

Project ini sudah disiapkan untuk deploy ke Render memakai:

```text
render.yaml
Dockerfile
```

Link aplikasi publik nantinya bisa dibuka di:

```text
https://<nama-service-render>.onrender.com/frontend/
```

Catatan penting:

- file `models/model_review.h5`
- file `models/tokenizer.json`
- file `models/training_metadata.json`

harus ikut ter-push ke GitHub agar image Render bisa memuat model yang sama
dengan versi lokal.
