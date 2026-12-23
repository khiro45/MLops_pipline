import torch
import pytest

from model import FraudDetectionMLP
from evaluation import evaluate, BINARY_CLASSIFICATION_METRICS


@pytest.fixture
def dummy_dataloader():
    features = torch.randn(100, 30)
    targets = torch.randint(0, 2, (100, 1)).float()
    dataset = torch.utils.data.TensorDataset(features, targets)
    return torch.utils.data.DataLoader(dataset, batch_size=32)


class TestEvaluate:
    def test_returns_all_metrics(self, dummy_dataloader):
        model = FraudDetectionMLP(input_dim=30)
        result = evaluate(
            model=model,
            dataloader=dummy_dataloader,
            metrics=BINARY_CLASSIFICATION_METRICS,
            device="cpu",
            graph_output_dir=None,
        )
        for metric_name in BINARY_CLASSIFICATION_METRICS:
            assert hasattr(result, metric_name)
            val = getattr(result, metric_name)
            assert 0.0 <= val <= 1.0, f"{metric_name}={val} out of range"

    def test_generates_graph(self, dummy_dataloader, tmp_path):
        model = FraudDetectionMLP(input_dim=30)
        result = evaluate(
            model=model,
            dataloader=dummy_dataloader,
            metrics=BINARY_CLASSIFICATION_METRICS,
            device="cpu",
            graph_output_dir=str(tmp_path),
        )
        assert result.graph_paths is not None
        assert len(result.graph_paths) > 0

    def test_no_graph_when_disabled(self, dummy_dataloader):
        model = FraudDetectionMLP(input_dim=30)
        result = evaluate(
            model=model,
            dataloader=dummy_dataloader,
            metrics=BINARY_CLASSIFICATION_METRICS,
            device="cpu",
            graph_output_dir=None,
        )
        assert result.graph_paths is None
