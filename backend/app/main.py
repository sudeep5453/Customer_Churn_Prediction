"""Main FastAPI application with live request latency/error telemetry middleware."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api import auth_routes, business_routes, data_routes, model_routes, prediction_routes
from backend.app.config import get_settings
from backend.app.services.bootstrap_service import init_db_and_seed
from ml.inference.predictor import is_model_trained

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db_and_seed()
    yield


app = FastAPI(
    title="ChurnInsight AI API",
    description="Enterprise Customer Churn Prediction & Explainable AI Retention Platform. Predict Smarter. Explain Clearly. Retain Better.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def telemetry_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if request.url.path.startswith("/api/"):
        business_routes.API_TELEMETRY["total_requests"] += 1
        if response.status_code >= 400:
            business_routes.API_TELEMETRY["error_responses"] += 1
        lats = business_routes.API_TELEMETRY["latencies_ms"]
        lats.append(round(elapsed_ms, 2))
        if len(lats) > 1000:
            del lats[:500]
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": "InternalServerError", "detail": str(exc)})


@app.get(f"{settings.API_PREFIX}/health", tags=["System"])
def health_check() -> dict:
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": "2.0.0",
        "tagline": "Predict Smarter. Explain Clearly. Retain Better.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models_ready": {"telecom": is_model_trained("telecom"), "ibm_telco": is_model_trained("ibm_telco")},
    }


app.include_router(auth_routes.router, prefix=settings.API_PREFIX)
app.include_router(data_routes.router, prefix=settings.API_PREFIX)
app.include_router(prediction_routes.router, prefix=settings.API_PREFIX)
app.include_router(model_routes.router, prefix=settings.API_PREFIX)
app.include_router(business_routes.router, prefix=settings.API_PREFIX)
