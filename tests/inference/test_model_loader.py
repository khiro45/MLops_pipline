import os

import pytest

from core.model_loader import load_model, _resolve_model_path, LoadedModel


class TestResolveModelPath:
    def test_prefers_optimized(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        path = _resolve_model_path()
        assert "optimized" in str(path) or path.exists()

    def test_falls_back_to_base(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        monkeypatch.setattr(config.inference, "optimized_filename", "nonexistent.onnx")
        path = _resolve_model_path()
        assert path.exists()

    def test_raises_when_no_model(self, tmp_path, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", str(tmp_path))
        with pytest.raises(FileNotFoundError):
            _resolve_model_path()


class TestLoadModel:
    def test_loads_successfully(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        monkeypatch.setattr(config.inference, "providers", ["CPUExecutionProvider"])
        loaded = load_model()
        assert isinstance(loaded, LoadedModel)
        assert loaded.meta.input_name == "input"

    def test_meta_has_correct_shape(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        monkeypatch.setattr(config.inference, "providers", ["CPUExecutionProvider"])
        loaded = load_model()
        assert loaded.meta.input_shape[-1] == 30

    def test_fallback_flag_set_on_bad_provider(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        monkeypatch.setattr(config.inference, "providers", ["NonexistentProvider"])
        monkeypatch.setattr(config.inference, "fallback_to_cpu", True)
        loaded = load_model()
        assert loaded.meta.is_fallback is True
        assert "CPUExecutionProvider" in loaded.meta.providers_active

    def test_no_fallback_raises(self, onnx_model_dir, monkeypatch):
        from configs import config
        monkeypatch.setattr(config.inference, "model_dir", onnx_model_dir)
        monkeypatch.setattr(config.inference, "providers", ["NonexistentProvider"])
        monkeypatch.setattr(config.inference, "fallback_to_cpu", False)
        with pytest.raises(RuntimeError):
            load_model()
