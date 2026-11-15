from typing import Callable, Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pydantic import BaseModel

# 1. Simple Pydantic Output
class EvalOutput(BaseModel):
    metrics: Dict[str, float]
    graph_paths: Optional[List[str]] = None


# 2. Clean Evaluation Function
@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], float]],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    graph_paths: Optional[List[str]] = None,
) -> EvalOutput:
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

    # Run all metrics with the exact same (preds, targets) -> float format
    results = {
        name: float(fn(preds_tensor, targets_tensor))
        for name, fn in metrics.items()
    }

    return EvalOutput(metrics=results, graph_paths=graph_paths)