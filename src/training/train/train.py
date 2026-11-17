import os
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

from model import FraudDetectionMLP
from dataset import get_dataloaders
from configs import config

def train_model(
    model=None,
    train_loader=None,
    val_loader=None,
    pos_weight=None,
    checkpoint_dir=None,
    checkpoint_interval=5,
):
    os.environ["MLFLOW_TRACKING_URI"] = config.training.ML_flow_uri
    os.environ["MLFLOW_TRACKING_TOKEN"] = config.training.ML_flow_token

    experiment_path = f"/{config.training.mlflow_repo_owner}/{config.training.experiment_name}"
    experiment = mlflow.get_experiment_by_name(experiment_path)

    if experiment is None:
        mlflow.create_experiment(
            experiment_path,
            tags={"mlflow.note.content": config.training.experiment_description}
        )
    mlflow.set_experiment(experiment_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing training pipeline on device: {device}")

    if train_loader is None or val_loader is None or pos_weight is None:
        train_loader, val_loader, pos_weight = get_dataloaders(
            csv_path=config.training.csv_path,
            batch_size=config.training.batch_size,
            test_size=config.training.test_size,
            seed=config.training.seed
        )
    pos_weight = pos_weight.to(device)

    if model is None:
        model = FraudDetectionMLP(input_dim=config.inference.input_dim).to(device)
    else:
        model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

    run_tags = {
        "mlflow.runName": "mlp-fraud-baseline",
        "mlflow.note.content": config.training.run_description,
        "git_commit": config.training.git_commit_hash,
        "repo_owner": config.training.mlflow_repo_owner
    }

    with mlflow.start_run(tags=run_tags):
        mlflow.log_params({
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "epochs": config.training.epochs,
            "optimizer": "AdamW",
            "git_commit": config.training.git_commit_hash
        })

        for epoch in range(config.training.epochs):
            model.train()
            train_loss = 0.0

            for features, targets in train_loader:
                features, targets = features.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, targets)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item() * features.size(0)

            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for features, targets in val_loader:
                    features, targets = features.to(device), targets.to(device)
                    outputs = model(features)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item() * features.size(0)

            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": optimizer.param_groups[0]['lr']
            }, step=epoch)

            print(f"Epoch [{epoch+1}/{config.training.epochs:02d}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if checkpoint_dir and (epoch + 1) % checkpoint_interval == 0:
                os.makedirs(checkpoint_dir, exist_ok=True)
                ckpt_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }, ckpt_path)
                mlflow.log_artifact(ckpt_path)
                print(f"Checkpoint saved: {ckpt_path}")

        torch.save(model.state_dict(), config.inference.model_weights_path)
        mlflow.log_artifact(config.inference.model_weights_path)

        print(f"Training completed successfully. Git Commit: {config.training.git_commit_hash} logged to MLflow.")

    return model

if __name__ == "__main__":
    train_model()