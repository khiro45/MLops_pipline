from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field, model_validator
from typing import Any, Dict, List, Optional
import subprocess
import os

class TrainingSettings(BaseSettings):
    # MLflow Tracking & Experimentation Envs
    ML_flow_uri: str = ""
    ML_flow_token: str = ""
    mlflow_repo_owner: str = ""

    # prefect orchestartion
    PREFECT_API_URL: str = ""
    PREFECT_API_KEY: str = ""

    # DVC remote (S3-compatible) credentials, exported as AWS_* env vars for dvc-s3.
    # Only applied when set, so a local .dvc/config.local keeps working.
    dvc_access_key_id: str = ""
    dvc_secret_access_key: str = Field(
        default="",
        validation_alias=AliasChoices("dvc_secret_access_key", "secret_access_key"),
    )
    dvc_region: str = ""

    GH_DISPATCH_TOKEN: str = ""
    REPO_NAME: str = ""
    # Dataset Parameters
    csv_path: str = "src/training/data/creditcard.csv"
    test_size: float = 0.2
    seed: int = 42
   
    # expiremnets meta data 
    experiment_name :str = 'test_1'
    experiment_description: str  = "just tests"
    run_description: str  = ''

    # device training
    device: str = "gpu"
    # Training Hyperparameters
    batch_size: int = 256
    epochs: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    @model_validator(mode="after")
    def _set_env_vars(self) -> "TrainingSettings":
        os.environ["MLFLOW_TRACKING_URI"] = self.ML_flow_uri
        os.environ["MLFLOW_TRACKING_USERNAME"] = self.mlflow_repo_owner
        os.environ["MLFLOW_TRACKING_PASSWORD"] = self.ML_flow_token
        os.environ["PREFECT_API_URL"] = self.PREFECT_API_URL
        os.environ["PREFECT_API_KEY"] = self.PREFECT_API_KEY
        if self.dvc_access_key_id:
            os.environ["AWS_ACCESS_KEY_ID"] = self.dvc_access_key_id
        if self.dvc_secret_access_key:
            os.environ["AWS_SECRET_ACCESS_KEY"] = self.dvc_secret_access_key
        if self.dvc_region:
            os.environ["AWS_DEFAULT_REGION"] = self.dvc_region
        return self

    @property
    def git_commit_hash(self) -> str:
        """Automatically extracts the current git commit hash for version coordination."""
        if os.environ.get("GIT_COMMIT"):  # set in the Docker image (no .git inside)
            return os.environ["GIT_COMMIT"]
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
        except Exception:
            return "unknown_git_commit"
    
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore",
        env_ignore_empty=True
    )
  


class InferenceSettings(BaseSettings):
    # Backend Serving Parameters (Does not require MLflow envs)
    model_weights_path: str = "fraud_mlp_weights.pt"
    input_dim: int = 30
    confidence_threshold: float = 0.5

    # ONNX model paths
    model_dir: str = "model_artifacts/onnx"
    model_filename: str = "model_final.onnx"
    optimized_filename: str = "model_final_optimized.onnx"
    scaler_path: str = "model_artifacts/scaler.joblib"

    # ONNX Runtime providers — same order as training export to avoid mismatches
    providers: List[str] = ["CPUExecutionProvider"]
    fallback_to_cpu: bool = True

    # TensorRT engine cache (used only when TensorrtExecutionProvider is in providers)
    trt_cache_dir: str = "trt_engine_cache"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True
    )

class PipelineSettings(BaseSettings):
    dvc_target: Optional[str] = None

    require_human_validation: bool = False
    benchmark_p95_threshold_ms: float = 50.0
    benchmark_ram_threshold_mb: float = 512.0

    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 5

    artifact_dir: str = "model_artifacts"
    temp_dir: str = "temp"
    weights_dir: str = "model_artifacts/weights"
    onnx_dir: str = "model_artifacts/onnx"
    eval_dir: str = "model_artifacts/eval"

    tuning_n_trials: int = 10
    tuning_epochs_per_trial: int = 3
    tuning_search_space: Dict[str, List[Any]] = {
        "lr": [1e-4, 5e-4, 1e-3, 5e-3],
        "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    }

    register_model: bool = True
    model_registry_name: str = "fraud-detection-mlp"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True
    )


class AppSettings(BaseSettings):
    training: TrainingSettings = TrainingSettings()
    inference: InferenceSettings = InferenceSettings()
    pipeline: PipelineSettings = PipelineSettings()

# Global config instance
config = AppSettings()
