import os
from typing import Callable, Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from pydantic import BaseModel, create_model
from torchmetrics.functional import (
    accuracy,
    precision,
    recall,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def wrap_metric(metric_fn: Callable, **kwargs) -> Callable[[torch.Tensor, torch.Tensor], float]:
    return lambda preds, targets: float(metric_fn(preds, targets, **kwargs).item())


# Both are plain dictionaries with the exact same structure
CLASSIFICATION_METRICS: Dict[str, Callable[[torch.Tensor, torch.Tensor], float]] = {
    "accuracy": wrap_metric(accuracy, task="multiclass", num_classes=3),
    "precision": wrap_metric(precision, task="multiclass", num_classes=3, average="macro"),
    "recall": wrap_metric(recall, task="multiclass", num_classes=3, average="macro"),
    "f1_score": wrap_metric(f1_score, task="multiclass", num_classes=3, average="macro"),
}

REGRESSION_METRICS: Dict[str, Callable[[torch.Tensor, torch.Tensor], float]] = {
    "mae": wrap_metric(mean_absolute_error),
    "mse": wrap_metric(mean_squared_error),
    "r2": wrap_metric(r2_score),
}


def _wrap_binary_metric(metric_fn: Callable, **kwargs) -> Callable[[torch.Tensor, torch.Tensor], float]:
    def fn(preds: torch.Tensor, targets: torch.Tensor) -> float:
        probs = torch.sigmoid(preds.squeeze(-1))
        return float(metric_fn(probs, targets.squeeze(-1).long(), **kwargs).item())
    return fn


BINARY_CLASSIFICATION_METRICS: Dict[str, Callable[[torch.Tensor, torch.Tensor], float]] = {
    "accuracy": _wrap_binary_metric(accuracy, task="binary"),
    "precision": _wrap_binary_metric(precision, task="binary"),
    "recall": _wrap_binary_metric(recall, task="binary"),
    "f1_score": _wrap_binary_metric(f1_score, task="binary"),
}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], float]],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    graph_output_dir: Optional[str] = "eval_graphs",
) -> BaseModel:
    model.eval()
    model.to(device)

    all_preds = []
    all_targets = []

    for x, y in dataloader:
        x = x.to(device)
        preds = model(x)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    preds_tensor = torch.cat(all_preds, dim=0)
    targets_tensor = torch.cat(all_targets, dim=0)

    # Compute each passed metric
    computed_values = {
        name: float(fn(preds_tensor, targets_tensor))
        for name, fn in metrics.items()
    }

    # Generate and save graph if requested
    saved_graph_paths = None
    if graph_output_dir:
        os.makedirs(graph_output_dir, exist_ok=True)
        saved_graph_paths = []

        plot_path = os.path.join(graph_output_dir, "metrics_summary.png")
        plt.figure(figsize=(8, 4))
        plt.bar(list(computed_values.keys()), list(computed_values.values()), color="#4C72B0")
        plt.title("Evaluation Metrics Summary")
        plt.ylabel("Score")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        saved_graph_paths.append(os.path.abspath(plot_path))

    # Build dynamic Pydantic schema matching the exact passed metric keys
    field_definitions = {name: (float, ...) for name in computed_values.keys()}
    field_definitions["graph_paths"] = (Optional[List[str]], None)

    DynamicEvalResults = create_model("EvalResults", **field_definitions)

    return DynamicEvalResults(
        **computed_values,
        graph_paths=saved_graph_paths,
    )