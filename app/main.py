from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.routers import analysis, health, legacy, predict


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API untuk menganalisis keaslian ulasan manual dan ulasan produk Shopee.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "frontend": "/frontend/",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> RedirectResponse:
    return RedirectResponse(url="/frontend/favicon.svg", status_code=307)


app.include_router(health.router)
app.include_router(predict.router, prefix="/api/v1", tags=["prediction"])
app.include_router(analysis.router, prefix="/api/v1", tags=["analysis"])
app.include_router(legacy.router, tags=["legacy"])
app.mount("/frontend", StaticFiles(directory="frontend", html=True), name="frontend")
