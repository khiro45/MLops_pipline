import os
import sys
import shutil

import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "training", "train"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "inference"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from model import FraudDetectionMLP
from model_optimise import export_model_to_onnx


@pytest.fixture(scope="session")
def onnx_model_dir(tmp_path_factory):
    """Export a real ONNX model to a temp dir for all inference tests."""
    model_dir = tmp_path_factory.mktemp("onnx_models")

    model = FraudDetectionMLP(input_dim=30)
    model.eval()

    onnx_path = str(model_dir / "model_final.onnx")
    session, _ = export_model_to_onnx(model, onnx_path=onnx_path)
    assert session is not None

    return str(model_dir)


@pytest.fixture
def test_client(onnx_model_dir, monkeypatch):
    """FastAPI TestClient with real ONNX model loaded."""
    monkeypatch.setenv("model_dir", onnx_model_dir)

    from configs import config
    monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
    monkeypatch.setattr(config.inference, "providers", ["CPUExecutionProvider"])
    monkeypatch.setattr(config.inference, "fallback_to_cpu", True)

    from main import app
    from fastapi.testclient import TestClient

    return TestClient(app)
