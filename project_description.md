End-to-End MLOps Pipeline: Real-Time Fraud Scoring

Built a full ML pipeline from data versioning through automated deployment with canary releases, as a personal project to apply MLOps concepts end-to-end.

- Versioned datasets with DVC on S3-compatible cloud storage (Backblaze), so every model traces back to the exact data it was trained on
- Orchestrated a 14-step training pipeline with Prefect, including pre-training architecture benchmarking (latency, RAM) and an optional human-in-the-loop approval gate
- Tuned hyperparameters with Optuna; optimized the model for inference via ONNX Runtime graph optimizations; all experiments tracked in MLflow (DagsHub)
- Automated deployment: models that pass evaluation register in the MLflow Model Registry, triggering a GitHub Actions workflow that builds, deploys, and runs canary promotion
- Implemented canary deployments with nginx traffic splitting — progressive weight shift from 10% to 100% with configurable intervals and one-command rollback
- Built the inference API with FastAPI + ONNX Runtime, instrumented with Prometheus metrics and monitored via Grafana
- CI/CD runs through GitHub Actions over a Tailscale VPN tunnel, dispatching training to a self-hosted server via SSH

Stack: Python, PyTorch, DVC, Backblaze S3, MLflow, Optuna, ONNX Runtime, Prefect, FastAPI, Docker Compose, Nginx, GitHub Actions, Tailscale, Prometheus, Grafana, Pydantic
