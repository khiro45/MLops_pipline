import os
import numpy as np
import torch
import onnxruntime as ort
import pytest

from model import FraudDetectionMLP
from model_optimise import export_model_to_onnx


@pytest.fixture
def trained_model():
    model = FraudDetectionMLP(input_dim=30)
    model.eval()
    return model


class TestOnnxExport:
    def test_export_creates_files(self, trained_model, tmp_path):
        onnx_path = str(tmp_path / "model.onnx")
        session, path = export_model_to_onnx(trained_model, onnx_path=onnx_path)
        assert session is not None
        assert os.path.isfile(onnx_path)

    def test_optimized_file_created(self, trained_model, tmp_path):
        onnx_path = str(tmp_path / "model.onnx")
        export_model_to_onnx(trained_model, onnx_path=onnx_path)
        optimized_path = str(tmp_path / "model_optimized.onnx")
        assert os.path.isfile(optimized_path)

    def test_onnx_inference_matches_pytorch(self, trained_model, tmp_path):
        onnx_path = str(tmp_path / "model.onnx")
        session, _ = export_model_to_onnx(trained_model, onnx_path=onnx_path)

        x = torch.randn(4, 30)
        with torch.no_grad():
            pytorch_out = trained_model(x).numpy()

        onnx_out = session.run(None, {"input": x.numpy()})[0]
        np.testing.assert_allclose(pytorch_out, onnx_out, atol=1e-5)

    def test_dynamic_batch_size(self, trained_model, tmp_path):
        onnx_path = str(tmp_path / "model.onnx")
        session, _ = export_model_to_onnx(trained_model, onnx_path=onnx_path)

        for batch_size in [1, 8, 32]:
            x = np.random.randn(batch_size, 30).astype(np.float32)
            out = session.run(None, {"input": x})[0]
            assert out.shape == (batch_size, 1)

    def test_input_output_names(self, trained_model, tmp_path):
        onnx_path = str(tmp_path / "model.onnx")
        session, _ = export_model_to_onnx(trained_model, onnx_path=onnx_path)
        assert session.get_inputs()[0].name == "input"
        assert session.get_outputs()[0].name == "output"
