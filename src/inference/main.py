from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from configs import config
from core.model_loader import load_model
from api.routes import health_router, predict_router
from prometheus_fastapi_instrumentator import Instrumentator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference")

_settings = config.inference


# ── Lifespan ─────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ONNX model from: %s", _settings.model_dir)
    app.state.model = load_model()
    yield
    logger.info("Shutting down — releasing ONNX session")
    if hasattr(app.state, "model"):
        del app.state.model


# ── App factory ──────────────────────────────────────────────────────


app = FastAPI(
    title="Fraud Detection Inference API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(predict_router)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")


# ── Entry point ──────────────────────────────────────────────────────


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=_settings.host, port=_settings.port, reload=True)
