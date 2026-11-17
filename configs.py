from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator
import subprocess
import os 

class TrainingSettings(BaseSettings):
    # MLflow Tracking & Experimentation Envs
    ML_flow_uri: str = ""
    ML_flow_token: str = ""
    mlflow_repo_owner: str = ""

    # prefect orchestartion 
    PREFECT_API_URL =""
    PREFECT_API_KEY = ""


    # Dataset Parameters
    csv_path: str = "creditcard.csv"
    test_size: float = 0.2
    seed: int = 42

    # expiremnets meta data 
    experiment_name :str 
    experiment_description: str 
    run_description: str 

    # device training 
    device = "gpu"
    # Training Hyperparameters
    batch_size: int = 256
    epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    ## setup env 
    os.environ["MLFLOW_TRACKING_URI"] = ML_flow_uri
    os.environ["MLFLOW_TRACKING_USERNAME"] = mlflow_repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = ML_flow_token
    os.environ["PREFECT_API_URL"]  = PREFECT_API_URL
    os.environ["PREFECT_API_KEY"]  = PREFECT_API_KEY

    
    @property
    def git_commit_hash(self) -> str:
        """Automatically extracts the current git commit hash for version coordination."""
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

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore",
        env_ignore_empty=True
    )

class AppSettings(BaseSettings):
    training: TrainingSettings = TrainingSettings()
    inference: InferenceSettings = InferenceSettings()

# Global config instance
config = AppSettings()
