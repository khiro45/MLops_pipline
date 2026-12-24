# MLOps Pipeline — Fraud Detection

An end-to-end MLOps pipeline built as a personal project to apply MLOps concepts in a single, working system. The use case — credit card fraud detection with a simple MLP — is intentionally straightforward so the focus stays on the **infrastructure and operations** around the model, not the model itself.

> **Development journal**: [`project_journal.md`](project_journal.md) documents the raw decision-making process, trade-offs, and struggles throughout development. It is a learning diary, not documentation.

---

## What This Project Demonstrates

- **Data versioning** with DVC backed by S3-compatible cloud storage (Backblaze)
- **Experiment tracking and model registry** with MLflow (hosted on DagsHub, decoupled from training/serving)
- **Orchestration** with Prefect, including human-in-the-loop approval gates
- **Hyperparameter tuning** with Optuna
- **Model optimization** — PyTorch → ONNX export with ONNX Runtime graph optimizations
- **Architecture benchmarking** before training (latency, RAM, compilation check)
- **Inference API** with FastAPI + ONNX Runtime, Prometheus metrics
- **Canary deployments** with nginx traffic splitting, progressive promotion, and rollback scripts
- **CI/CD** with GitHub Actions, SSH via Tailscale to a self-hosted training server
- **Monitoring** with Prometheus + Grafana

### Intentional Scope Boundaries

This project avoids over-engineering. Some things are **out of scope by design**, not by oversight:

| Not included | Why |
|---|---|
| Distributed training (DDP) | Planned but deferred — want to explore it deeply rather than add a shallow implementation |
| Feature store | Abandoned — adds complexity without value for a single-dataset project |
| Preprocessing pipeline | Acknowledged as important but skipped to focus on the ops layer |
| Retraining pipeline | Partially designed (see journal), not fully wired yet |
| Drift monitoring (Evidently) | Prometheus/Grafana are present; Evidently was not added |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│  GitHub Actions                                                     │
│                                                                     │
│  push to train_branch ──► Training Workflow                         │
│                            │  Tailscale VPN + SSH                   │
│                            ▼                                        │
│                     ┌──────────────┐                                │
│                     │  Training    │                                │
│                     │  Server      │                                │
│                     │              │                                │
│                     │  Prefect     │      ┌──────────┐              │
│                     │  Pipeline ───┼─────►│  MLflow  │              │
│                     │  (14 steps)  │      │  Registry│              │
│                     └──────┬───────┘      │ (DagsHub)│              │
│                            │              └──────────┘              │
│                            │ repository_dispatch                    │
│                            ▼                                        │
│                     Deploy Workflow                                  │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────┐        │
│  │  Deployment Server (self-hosted runner)                  │        │
│  │                                                          │        │
│  │   nginx :80                                              │        │
│  │   ┌──────────────────────────┐                           │        │
│  │   │  stable (W%) ──► inference-stable :8000              │        │
│  │   │  canary (W%) ──► inference-canary :8000              │        │
│  │   └──────────────────────────┘                           │        │
│  │                                                          │        │
│  │   canary_promote.sh  (gradual weight shift)              │        │
│  │   canary_rollback.sh (instant rollback)                  │        │
│  │                                                          │        │
│  │   Prometheus :9090 ──► Grafana :3000                     │        │
│  └──────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────┘

                     ┌──────────┐
                     │   DVC    │
                     │  Remote  │
                     │(Backblaze│
                     │   S3)   │
                     └──────────┘
```

### Training Pipeline Steps (Prefect)

```
 1. Fetch data (DVC pull)
 2. Prepare data (load, scale, split)
 3. Compile test (verify model exports to ONNX before training)
 4. Benchmark architecture (p95 latency, RAM footprint)
 5. Validation gate (human-in-the-loop or automatic threshold)
 6. Train model (PyTorch, with checkpoints)
 7. Evaluate trained model
 8. Save weights
 9. Hyperparameter tuning (Optuna)
10. Evaluate tuned model
11. Export final ONNX model
12. Register in MLflow model registry
13. Trigger deploy workflow (GitHub repository_dispatch)
```

### Deployment Flow

1. GitHub Actions builds the inference Docker image
2. Downloads the registered model from MLflow
3. Starts a canary container alongside stable
4. `canary_promote.sh` gradually shifts nginx traffic (configurable interval and increment)
5. At 100%, the canary model replaces stable and the canary container is removed
6. `canary_rollback.sh` instantly reverts to stable if anything goes wrong

---

## Project Structure

```
.
├── configs.py                          # Shared config (Pydantic Settings) for training + inference
├── pyproject.toml                      # Root project: dev deps, pytest config
│
├── src/
│   ├── training/
│   │   ├── pyproject.toml              # Training dependencies (PyTorch, MLflow, Prefect, etc.)
│   │   ├── uv.lock
│   │   ├── data.dvc                    # DVC pointer to the dataset
│   │   ├── data/                       # Local data directory (git-ignored, pulled via DVC)
│   │   ├── scripts/
│   │   │   ├── run_train.py            # Standalone training entry point
│   │   │   └── run_optimise.py         # Standalone ONNX export entry point
│   │   └── train/
│   │       ├── pipeline.py             # Prefect flow — orchestrates all steps
│   │       ├── model.py                # FraudDetectionMLP (PyTorch nn.Module)
│   │       ├── dataset.py              # Data loading, scaling, DataLoader creation
│   │       ├── train.py                # Training loop with MLflow logging
│   │       ├── evaluation.py           # Metric computation (accuracy, F1, precision, recall)
│   │       ├── model_tune.py           # Optuna hyperparameter tuning
│   │       ├── model_optimise.py       # PyTorch → ONNX export + ONNX Runtime optimization
│   │       ├── benchmarks.py           # Latency/RAM benchmarking of ONNX model
│   │       └── pull_data.py            # DVC pull wrapper
│   │
│   └── inference/
│       ├── pyproject.toml              # Inference dependencies (FastAPI, ONNX Runtime)
│       ├── uv.lock
│       ├── main.py                     # FastAPI app entry point
│       ├── core/
│       │   └── model_loader.py         # ONNX session loading with provider fallback
│       └── api/
│           ├── schemas.py              # Request/response Pydantic models
│           ├── dependencies.py         # FastAPI dependency injection
│           └── routes/
│               ├── health.py           # /health and /model/meta endpoints
│               └── predict.py          # /predict endpoint
│
├── tests/
│   ├── conftest.py
│   ├── training/
│   │   ├── test_model.py               # Model shape, gradients, determinism
│   │   ├── test_dataset.py             # Data loading, splits, scaler
│   │   ├── test_evaluation.py          # Metric computation
│   │   └── test_onnx_export.py         # ONNX export, parity with PyTorch
│   └── inference/
│       ├── conftest.py                 # Exports a real ONNX model + TestClient fixture
│       ├── test_health.py              # Health endpoint
│       ├── test_predict.py             # Prediction endpoint (valid, invalid, batch)
│       └── test_model_loader.py        # Model loading, fallback, missing model
│
├── docker/
│   ├── Dockerfile.train                # Training image (uv + DVC + Prefect)
│   ├── Dockerfile.inference            # Inference image (uv + FastAPI + ONNX Runtime)
│   ├── docker-compose.yml              # stable + canary + nginx + Prometheus + Grafana
│   ├── nginx/
│   │   ├── nginx.conf.template         # Canary config with weight placeholders
│   │   └── stable-only.conf            # Default: 100% stable traffic
│   └── prometheus/
│       └── prometheus.yml              # Scrape config for stable + canary
│
├── deploy/
│   ├── canary_promote.sh               # Gradual traffic shift (configurable interval/step)
│   └── canary_rollback.sh              # Instant rollback to stable
│
├── .github/workflows/
│   ├── run_train_pipeline.yaml         # SSH into training server, build + run training image
│   ├── run_training_pipeline.yml       # Lightweight variant (direct SSH + nohup)
│   └── deploy.yml                      # Build inference image, deploy canary, promote
│
├── .dvc/                               # DVC configuration
├── .dockerignore
├── .gitignore
├── .env.example
├── project_journal.md                  # Raw development journal
└── project_description.md              # One-paragraph project summary
```

---

## Key Design Decisions

| Decision | Reasoning |
|---|---|
| **Prefect** over Airflow/DVC pipelines | Airflow is too heavy for 1–2 pipelines. DVC pipelines lack human-in-the-loop and failure recovery. |
| **Benchmark before training** | Catches unfit architectures (latency, RAM) before spending hours on training. |
| **MLflow on DagsHub** (not self-hosted) | Decoupled from training/serving — if training or the backend goes down, the registry still stands. |
| **GitHub runner as dispatcher** | Separates CI orchestration from compute. The runner triggers training via SSH; it doesn't run training itself. |
| **Tailscale + SSH** over webhooks | Simpler to secure. Tailscale creates a private tunnel; no public endpoints to protect. |
| **Canary with nginx** (not K8s) | Wanted to understand the mechanics (traffic splitting, rollback) before abstracting them away. |
| **Model as volume, not baked into image** | Keeps images small and reusable across model versions. |
| **Shared `configs.py`** | Single source of truth for settings between training and inference. Reduces mismatches. |
| **ONNX for serving** | Hardware-agnostic, faster inference than raw PyTorch, provider fallback (CPU/CUDA/TensorRT). |

---

## Running Locally

**Prerequisites**: Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
# Install dev dependencies
uv sync

# Run tests
uv run pytest

# Training (requires .env with MLflow/DVC/Prefect credentials)
cd src/training/train
python pipeline.py

# Inference (requires ONNX model files in model_artifacts/onnx/)
cd src/inference
python main.py
# → http://localhost:8000/health
# → http://localhost:8000/predict

# Docker deployment
cd docker
docker compose up -d                              # stable only
CANARY_TAG=v2 docker compose --profile canary up -d  # + canary
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data versioning | DVC + Backblaze S3 |
| Experiment tracking | MLflow (DagsHub) |
| Orchestration | Prefect |
| Training | PyTorch |
| Hyperparameter tuning | Optuna |
| Model optimization | ONNX + ONNX Runtime |
| Serving | FastAPI + Uvicorn |
| Deployment | Docker Compose + Nginx (canary) |
| CI/CD | GitHub Actions + Tailscale + SSH |
| Monitoring | Prometheus + Grafana |
| Config | Pydantic Settings |
