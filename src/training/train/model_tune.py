import copy
import os
from typing import Any, Callable, Dict, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import optuna
from optuna.samplers import BaseSampler, TPESampler, RandomSampler, GridSampler
from pydantic import BaseModel


class TuningResults(BaseModel):
    best_params: Dict[str, Any]
    best_score: float
    tuned_model_path: str


def tune_model(
    model_path: str,
    model_builder: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    search_space: Dict[str, List[Any]],
    eval_metric: Callable[[torch.Tensor, torch.Tensor], float],
    sampler: BaseSampler = TPESampler(),  # Built-in Optuna algorithm
    n_trials: int = 10,
    epochs_per_trial: int = 3,
    output_model_path: str = "tuned_model.pt",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> TuningResults:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    base_state_dict = torch.load(model_path, map_location=device, weights_only=True)
    best_model_state = None
    best_score_tracker = float("-inf")

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_model_state, best_score_tracker

        params = {k: trial.suggest_categorical(k, v) for k, v in search_space.items()}

        model = model_builder().to(device)
        model.load_state_dict(copy.deepcopy(base_state_dict))

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params.get("lr", 1e-3),
            weight_decay=params.get("weight_decay", 0.0),
        )
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for _ in range(epochs_per_trial):
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                all_preds.append(model(x.to(device)).cpu())
                all_targets.append(y.cpu())

        score = float(eval_metric(torch.cat(all_preds), torch.cat(all_targets)))

        if score > best_score_tracker:
            best_score_tracker = score
            best_model_state = copy.deepcopy(model.state_dict())

        return score

    # Optuna handles the entire search algorithm natively
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    parent_dir = os.path.dirname(output_model_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    torch.save(best_model_state, output_model_path)

    return TuningResults(
        best_params=study.best_params,
        best_score=float(study.best_value),
        tuned_model_path=os.path.abspath(output_model_path),
    )