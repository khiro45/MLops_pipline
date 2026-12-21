from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


# ── Request ──────────────────────────────────────────────────────────


class PredictionRequest(BaseModel):
    features: List[List[float]]


# ── Response ─────────────────────────────────────────────────────────


class PredictionResult(BaseModel):
    prediction: int
    probability: float
    label: str


class PredictionResponse(BaseModel):
    results: List[PredictionResult]
    model_provider: str


# ── Health / Meta ────────────────────────────────────────────────────


class ModelInfo(BaseModel):
    input_name: str
    input_shape: List[Optional[int]]
    input_type: str
    output_name: str
    output_shape: List[Optional[int]]
    output_type: str
    providers_active: List[str]
    load_time_ms: float
    model_path: str
    is_fallback: bool
    confidence_threshold: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_info: Optional[ModelInfo] = None
