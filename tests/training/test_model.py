import torch
import pytest
from model import FraudDetectionMLP


class TestFraudDetectionMLP:
    def test_output_shape_single(self):
        model = FraudDetectionMLP(input_dim=30)
        model.eval()
        x = torch.randn(1, 30)
        out = model(x)
        assert out.shape == (1, 1)

    def test_output_shape_batch(self):
        model = FraudDetectionMLP(input_dim=30)
        model.eval()
        x = torch.randn(64, 30)
        out = model(x)
        assert out.shape == (64, 1)

    def test_custom_input_dim(self):
        model = FraudDetectionMLP(input_dim=50)
        model.eval()
        x = torch.randn(8, 50)
        out = model(x)
        assert out.shape == (8, 1)

    def test_output_is_raw_logits(self):
        model = FraudDetectionMLP(input_dim=30)
        model.eval()
        x = torch.randn(16, 30)
        out = model(x)
        assert out.min() < 0 or out.max() > 1, "Output should be raw logits, not bounded"

    def test_gradients_flow(self):
        model = FraudDetectionMLP(input_dim=30)
        model.train()
        x = torch.randn(8, 30)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_deterministic_eval(self):
        model = FraudDetectionMLP(input_dim=30)
        model.eval()
        x = torch.randn(4, 30)
        out1 = model(x)
        out2 = model(x)
        assert torch.allclose(out1, out2), "Eval mode should be deterministic"
