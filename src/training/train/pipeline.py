import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import mlflow
import httpx
from torchmetrics.functional import f1_score as f1_fn

from prefect import flow, task, pause_flow_run, get_run_logger
from prefect.input import RunInput

from configs import config
from pull_data import run_dvc_pull
from dataset import get_dataloaders
from evaluation import evaluate, BINARY_CLASSIFICATION_METRICS
from model import FraudDetectionMLP as Model
from model_optimise import export_model_to_onnx
from benchmarks import run_benchmarks
from train import train_model
from model_tune import tune_model


# ── Prefect input schema for human-in-the-loop ──────────────────────

class BenchmarkApproval(RunInput):
    approved: bool
    notes: str = ""


# ── Tasks ────────────────────────────────────────────────────────────

@task(name="fetch-data", retries=2, retry_delay_seconds=30)
def fetch_data_task():
    logger = get_run_logger()
    logger.info("Pulling data via DVC...")
    success = run_dvc_pull(target=config.pipeline.dvc_target)
    if not success:
        raise RuntimeError("DVC pull failed - check remote configuration")
    logger.info("Data fetched successfully")


@task(name="prepare-data")
def prepare_data_task():
    logger = get_run_logger()
    logger.info("Loading and preprocessing dataset...")
    scaler_path = os.path.join(config.pipeline.artifact_dir, "scaler.joblib")
    os.makedirs(config.pipeline.artifact_dir, exist_ok=True)
    train_loader, val_loader, pos_weight = get_dataloaders(
        csv_path=config.training.csv_path,
        batch_size=config.training.batch_size,
        test_size=config.training.test_size,
        seed=config.training.seed,
        scaler_save_path=scaler_path,
    )
    logger.info(
        f"Data ready: {len(train_loader.dataset)} train / "
        f"{len(val_loader.dataset)} val samples"
    )
    return train_loader, val_loader, pos_weight


@task(name="compile-test")
def compile_test_task():
    logger = get_run_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(input_dim=config.inference.input_dim).to(device)
    model.eval()

    os.makedirs(config.pipeline.temp_dir, exist_ok=True)
    temp_onnx = os.path.join(config.pipeline.temp_dir, "pre_train_check.onnx")

    logger.info("Testing model ONNX compilation...")
    ort_session, onnx_path = export_model_to_onnx(model, onnx_path=temp_onnx)

    if ort_session is None:
        raise RuntimeError(
            "Model failed ONNX compilation - fix the architecture before training"
        )

    logger.info("ONNX compilation check passed")
    return onnx_path


@task(name="run-benchmarks")
def benchmark_task(onnx_path: str):
    logger = get_run_logger()
    logger.info("Running inference benchmarks on untrained architecture...")

    results = run_benchmarks(
        model_path=onnx_path,
        dummy_input_shape=(1, config.inference.input_dim),
        num_iterations=50,
        graph_output_path=os.path.join(
            config.pipeline.temp_dir, "pre_train_latency.png"
        ),
    )

    logger.info(
        f"Benchmarks: p95={results.p95_inference_time:.2f}ms | "
        f"RAM={results.model_ram_footprint:.1f}MB | "
        f"mean={results.mean_inference_time:.2f}ms"
    )
    return results


@task(name="validate-benchmarks")
def validate_benchmarks_task(benchmark_results):
    logger = get_run_logger()
    p95 = benchmark_results.p95_inference_time
    ram = benchmark_results.model_ram_footprint

    if config.pipeline.require_human_validation:
        logger.info(
            f"Human validation required. "
            f"Results: p95={p95:.2f}ms, RAM={ram:.1f}MB. "
            f"Pausing for approval..."
        )
        approval = pause_flow_run(
            wait_for_input=BenchmarkApproval, timeout=3600
        )
        if not approval.approved:
            raise RuntimeError(
                f"Benchmarks rejected by reviewer: {approval.notes}"
            )
        logger.info(f"Benchmarks approved: {approval.notes}")
    else:
        p95_ok = p95 <= config.pipeline.benchmark_p95_threshold_ms
        ram_ok = ram <= config.pipeline.benchmark_ram_threshold_mb

        if not (p95_ok and ram_ok):
            failures = []
            if not p95_ok:
                failures.append(
                    f"p95 latency {p95:.2f}ms > "
                    f"{config.pipeline.benchmark_p95_threshold_ms}ms"
                )
            if not ram_ok:
                failures.append(
                    f"RAM {ram:.1f}MB > "
                    f"{config.pipeline.benchmark_ram_threshold_mb}MB"
                )
            raise RuntimeError(
                f"Benchmark validation failed: {'; '.join(failures)}"
            )

        logger.info("Benchmarks passed automatic threshold check")


@task(name="train-model", timeout_seconds=7200)
def train_task(train_loader, val_loader, pos_weight):
    logger = get_run_logger()
    logger.info(
        f"Starting training: {config.training.epochs} epochs | "
        f"checkpoints every {config.pipeline.checkpoint_interval} epochs "
        f"-> {config.pipeline.checkpoint_dir}"
    )
    trained_model = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        pos_weight=pos_weight,
        checkpoint_dir=config.pipeline.checkpoint_dir,
        checkpoint_interval=config.pipeline.checkpoint_interval,
    )
    logger.info("Training complete")
    return trained_model


@task(name="evaluate-model")
def evaluate_task(model, val_loader, stage: str):
    logger = get_run_logger()
    logger.info(f"Evaluating model ({stage})...")

    graph_dir = os.path.join(config.pipeline.eval_dir, stage)
    os.makedirs(graph_dir, exist_ok=True)
    results = evaluate(
        model=model,
        dataloader=val_loader,
        metrics=BINARY_CLASSIFICATION_METRICS,
        graph_output_dir=graph_dir,
    )

    for field in results.model_fields:
        if field != "graph_paths":
            logger.info(f"  {field}: {getattr(results, field):.4f}")

    return results


@task(name="save-model")
def save_model_task(model):
    logger = get_run_logger()
    os.makedirs(config.pipeline.weights_dir, exist_ok=True)

    weights_path = os.path.join(config.pipeline.weights_dir, "trained_weights.pt")
    torch.save(model.state_dict(), weights_path)
    logger.info(f"Trained weights saved: {weights_path}")
    return weights_path


@task(name="tune-model", timeout_seconds=7200)
def tune_task(weights_path: str, train_loader, val_loader):
    logger = get_run_logger()
    logger.info(
        f"Hyperparameter tuning: {config.pipeline.tuning_n_trials} trials..."
    )

    def model_builder():
        return Model(input_dim=config.inference.input_dim)

    def eval_metric(preds, targets):
        probs = torch.sigmoid(preds).squeeze()
        return float(
            f1_fn(probs, targets.squeeze().long(), task="binary").item()
        )

    tuned_path = os.path.join(config.pipeline.weights_dir, "tuned_weights.pt")

    results = tune_model(
        model_path=weights_path,
        model_builder=model_builder,
        train_loader=train_loader,
        val_loader=val_loader,
        search_space=config.pipeline.tuning_search_space,
        eval_metric=eval_metric,
        n_trials=config.pipeline.tuning_n_trials,
        epochs_per_trial=config.pipeline.tuning_epochs_per_trial,
        output_model_path=tuned_path,
    )

    logger.info(f"Tuning complete. Best F1: {results.best_score:.4f}")
    logger.info(f"Best params: {results.best_params}")
    return results


@task(name="load-tuned-model")
def load_tuned_model_task(tuned_model_path: str):
    model = Model(input_dim=config.inference.input_dim)
    model.load_state_dict(
        torch.load(tuned_model_path, map_location="cpu", weights_only=True)
    )
    return model


@task(name="export-final-onnx")
def export_final_task(model):
    logger = get_run_logger()
    os.makedirs(config.pipeline.onnx_dir, exist_ok=True)
    final_onnx = os.path.join(config.pipeline.onnx_dir, "model_final.onnx")

    logger.info(f"Exporting final ONNX model -> {final_onnx}")
    ort_session, onnx_path = export_model_to_onnx(model, onnx_path=final_onnx)

    if ort_session is None:
        raise RuntimeError("Final ONNX export failed")

    logger.info("Final ONNX model exported")
    return onnx_path


@task(name="trigger-deploy")
def trigger_deploy_task(model_version: str, run_id: str):
    logger = get_run_logger()

    if not config.training.GH_DISPATCH_TOKEN or not config.training.REPO_NAME:
        logger.warning("GH_DISPATCH_TOKEN or REPO_NAME not set — skipping deploy trigger")
        return

    url = f"https://api.github.com/repos/{config.training.REPO_NAME.strip()}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {config.training.GH_DISPATCH_TOKEN.strip()}",
    }
    payload = {
        "event_type": "model-registered",
        "client_payload": {
            "model_version": model_version,
            "run_id": run_id,
            "model_name": config.pipeline.model_registry_name,
        },
    }

    logger.info(f"Triggering deploy workflow on {config.training.REPO_NAME}...")
    resp = httpx.post(url, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    logger.info("Deploy workflow triggered successfully")


@task(name="register-model")
def register_task(onnx_path: str):
    logger = get_run_logger()

    if not config.pipeline.register_model:
        logger.info("Model registration skipped (disabled in config)")
        return None

    logger.info(
        f"Registering model as '{config.pipeline.model_registry_name}'..."
    )

    pytorch_registry_name = f"{config.pipeline.model_registry_name}-pytorch"

    with mlflow.start_run(run_name="model-registration"):
        for subdir in [config.pipeline.weights_dir, config.pipeline.eval_dir]:
            if os.path.isdir(subdir):
                mlflow.log_artifacts(subdir, artifact_path=os.path.basename(subdir))
        scaler_path = os.path.join(config.pipeline.artifact_dir, "scaler.joblib")
        if os.path.isfile(scaler_path):
            mlflow.log_artifact(scaler_path)

        import onnx as _onnx
        onnx_model = _onnx.load(onnx_path)
        registered = mlflow.onnx.log_model(
            onnx_model,
            name="model",
            registered_model_name=config.pipeline.model_registry_name,
        )

        tuned_weights = os.path.join(config.pipeline.weights_dir, "tuned_weights.pt")
        if os.path.isfile(tuned_weights):
            pytorch_model = Model(input_dim=config.inference.input_dim)
            pytorch_model.load_state_dict(
                torch.load(tuned_weights, map_location="cpu", weights_only=True)
            )
            mlflow.pytorch.log_model(
                pytorch_model,
                artifact_path="pytorch_model",
                registered_model_name=pytorch_registry_name,
            )
            logger.info(f"PyTorch weights registered as '{pytorch_registry_name}'")

        version = registered.registered_model_version
        client = mlflow.tracking.MlflowClient()
        client.set_model_version_tag(
            config.pipeline.model_registry_name,
            version,
            "base_version",
            version,
        )
        client.set_model_version_tag(
            config.pipeline.model_registry_name,
            version,
            "git_commit",
            config.training.git_commit_hash,
        )

    logger.info(
        f"Model registered: v{version} (run: {registered.run_id})"
    )
    return registered


# ── Main Flow ────────────────────────────────────────────────────────

@flow(name="fraud-detection-training-pipeline", log_prints=True)
def run_pipeline():
    # 1. Fetch data via DVC
    fetch_data_task()

    # 2. Load and preprocess
    train_loader, val_loader, pos_weight = prepare_data_task()

    # 3. Test model compiles to ONNX
    temp_onnx_path = compile_test_task()

    # 4. Benchmark the untrained architecture
    benchmark_results = benchmark_task(temp_onnx_path)

    # 5. Gate: human approval or automatic threshold
    validate_benchmarks_task(benchmark_results)

    # 6. Train with checkpoints (dir is a mounted volume)
    trained_model = train_task(train_loader, val_loader, pos_weight)

    # 7. Evaluate trained model
    evaluate_task(trained_model, val_loader, "post_training")

    # 8. Save trained weights
    weights_path = save_model_task(trained_model)

    # 9. Hyperparameter tuning via Optuna
    tuning_results = tune_task(weights_path, train_loader, val_loader)

    # 10. Load tuned model
    tuned_model = load_tuned_model_task(tuning_results.tuned_model_path)

    # 11. Evaluate tuned model
    evaluate_task(tuned_model, val_loader, "post_tuning")

    # 12. Final ONNX export
    final_onnx_path = export_final_task(tuned_model)

    # 13. Register in MLflow model registry
    registered = register_task(final_onnx_path)

    # 14. Trigger deploy workflow via GitHub repository_dispatch
    if registered is not None:
        trigger_deploy_task(
            model_version=str(registered.registered_model_version),
            run_id=registered.run_id,
        )


if __name__ == "__main__":
    run_pipeline()
