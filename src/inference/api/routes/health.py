from fastapi import APIRouter, Depends

from configs import config
from core.model_loader import LoadedModel
from api.dependencies import get_model
from api.schemas import HealthResponse, ModelInfo

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(model: LoadedModel = Depends(get_model)):
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_info=ModelInfo(
            input_name=model.meta.input_name,
            input_shape=model.meta.input_shape,
            input_type=model.meta.input_type,
            output_name=model.meta.output_name,
            output_shape=model.meta.output_shape,
            output_type=model.meta.output_type,
            providers_active=model.meta.providers_active,
            load_time_ms=model.meta.load_time_ms,
            model_path=model.meta.model_path,
            is_fallback=model.meta.is_fallback,
            confidence_threshold=config.inference.confidence_threshold,
        ),
    )


@router.get("/model/meta")
def model_meta(model: LoadedModel = Depends(get_model)):
    return {
        "inputs": [
            {"name": i.name, "shape": i.shape, "type": i.type}
            for i in model.session.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": o.shape, "type": o.type}
            for o in model.session.get_outputs()
        ],
        "providers_active": model.session.get_providers(),
        "is_fallback": model.meta.is_fallback,
        "model_path": model.meta.model_path,
    }
