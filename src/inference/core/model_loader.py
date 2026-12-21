from __future__ import annotations

import time
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Sequence

import onnxruntime as ort

from configs import config

logger = logging.getLogger("inference.model_loader")

_settings = config.inference


# ── Data structures ─────────────────────────────────────────────────


@dataclass
class ModelMeta:
    input_name: str
    input_shape: List[Optional[int]]
    input_type: str
    output_name: str
    output_shape: List[Optional[int]]
    output_type: str
    providers_active: List[str]
    load_time_ms: float
    model_path: str
    is_fallback: bool = False


@dataclass
class LoadedModel:
    session: ort.InferenceSession
    meta: ModelMeta


# ── Path resolution ─────────────────────────────────────────────────


def _resolve_model_path() -> Path:
    model_dir = Path(_settings.model_dir)
    optimized = model_dir / _settings.optimized_filename
    base = model_dir / _settings.model_filename

    if optimized.exists():
        logger.info("Using pre-optimized model: %s", optimized)
        return optimized
    if base.exists():
        logger.info("Using base model: %s", base)
        return base

    raise FileNotFoundError(
        f"No ONNX model found in {model_dir}. "
        f"Looked for {_settings.optimized_filename} and {_settings.model_filename}"
    )


# ── Session creation ────────────────────────────────────────────────


def _build_session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def _build_provider_options(providers: Sequence[str]) -> list:
    options: list = []
    for p in providers:
        if p == "TensorrtExecutionProvider":
            cache_dir = Path(_settings.trt_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            options.append({
                "trt_engine_cache_enable": "1",
                "trt_engine_cache_path": str(cache_dir),
                "trt_fp16_enable": "1",
            })
        else:
            options.append({})
    return options


def _try_load(
    model_path: Path,
    providers: Sequence[str],
    opts: ort.SessionOptions,
) -> Optional[ort.InferenceSession]:
    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=list(providers),
            provider_options=_build_provider_options(providers),
        )
    except Exception as exc:
        logger.warning("Failed to load with providers %s: %s", providers, exc)
        return None


# ── Metadata extraction ─────────────────────────────────────────────


def _extract_meta(
    session: ort.InferenceSession,
    model_path: Path,
    load_time_ms: float,
    is_fallback: bool,
) -> ModelMeta:
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    return ModelMeta(
        input_name=inp.name,
        input_shape=list(inp.shape),
        input_type=inp.type,
        output_name=out.name,
        output_shape=list(out.shape),
        output_type=out.type,
        providers_active=session.get_providers(),
        load_time_ms=load_time_ms,
        model_path=str(model_path),
        is_fallback=is_fallback,
    )


# ── Public API ───────────────────────────────────────────────────────


def load_model() -> LoadedModel:
    model_path = _resolve_model_path()
    opts = _build_session_options()
    providers = list(_settings.providers)

    t0 = time.perf_counter()
    session = _try_load(model_path, providers, opts)
    is_fallback = False

    if session is None and _settings.fallback_to_cpu:
        logger.warning("Primary providers failed, falling back to CPU")
        providers = ["CPUExecutionProvider"]
        session = _try_load(model_path, providers, opts)
        is_fallback = True

    if session is None:
        raise RuntimeError(
            f"Could not load model from {model_path} with any provider. "
            f"Configured: {_settings.providers}, "
            f"fallback_to_cpu={_settings.fallback_to_cpu}"
        )

    load_time_ms = (time.perf_counter() - t0) * 1000
    meta = _extract_meta(session, model_path, load_time_ms, is_fallback)

    logger.info(
        "Model loaded in %.1fms | providers=%s | input=%s %s | fallback=%s",
        meta.load_time_ms, meta.providers_active,
        meta.input_name, meta.input_shape, meta.is_fallback,
    )
    return LoadedModel(session=session, meta=meta)
