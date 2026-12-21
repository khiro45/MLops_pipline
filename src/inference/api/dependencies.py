from fastapi import Request

from core.model_loader import LoadedModel


def get_model(request: Request) -> LoadedModel:
    return request.app.state.model
