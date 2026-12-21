import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from configs import config
from core.model_loader import LoadedModel
from api.dependencies import get_model
from api.schemas import PredictionRequest, PredictionResponse, PredictionResult

router = APIRouter(tags=["inference"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@router.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    model: LoadedModel = Depends(get_model),
):
    expected_dim = model.meta.input_shape[-1]
    if expected_dim is not None:
        for i, row in enumerate(payload.features):
            if len(row) != expected_dim:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Row {i}: expected {expected_dim} features, got {len(row)}. "
                        f"Model input spec: name='{model.meta.input_name}', "
                        f"shape={model.meta.input_shape}"
                    ),
                )

    input_array = np.array(payload.features, dtype=np.float32)
    raw_output = model.session.run(None, {model.meta.input_name: input_array})[0]
    probabilities = _sigmoid(raw_output).flatten()

    threshold = config.inference.confidence_threshold
    results = []
    for prob in probabilities:
        pred = int(prob >= threshold)
        results.append(PredictionResult(
            prediction=pred,
            probability=round(float(prob), 6),
            label="fraud" if pred == 1 else "legitimate",
        ))

    return PredictionResponse(
        results=results,
        model_provider=model.meta.providers_active[0],
    )
