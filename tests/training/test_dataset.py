import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from dataset import CreditCardDataset, get_dataloaders


@pytest.fixture
def dummy_csv(tmp_path):
    n_samples = 200
    rng = np.random.RandomState(42)
    data = rng.randn(n_samples, 30)
    labels = rng.choice([0, 1], size=n_samples, p=[0.95, 0.05])
    columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    df = pd.DataFrame(data, columns=columns)
    df["Class"] = labels
    path = tmp_path / "test_data.csv"
    df.to_csv(path, index=False)
    return str(path)


class TestCreditCardDataset:
    def test_length(self):
        features = np.random.randn(100, 30).astype(np.float32)
        targets = np.random.randint(0, 2, size=100).astype(np.float32)
        ds = CreditCardDataset(features, targets)
        assert len(ds) == 100

    def test_item_shapes(self):
        features = np.random.randn(50, 30).astype(np.float32)
        targets = np.random.randint(0, 2, size=50).astype(np.float32)
        ds = CreditCardDataset(features, targets)
        x, y = ds[0]
        assert x.shape == (30,)
        assert y.shape == (1,)

    def test_dtypes(self):
        features = np.random.randn(10, 30).astype(np.float32)
        targets = np.random.randint(0, 2, size=10).astype(np.float32)
        ds = CreditCardDataset(features, targets)
        x, y = ds[0]
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32


class TestGetDataloaders:
    def test_returns_loaders_and_weight(self, dummy_csv, tmp_path):
        train_loader, val_loader, pos_weight = get_dataloaders(
            csv_path=dummy_csv,
            batch_size=32,
            test_size=0.2,
            seed=42,
            scaler_save_path=str(tmp_path / "scaler.joblib"),
        )
        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0
        assert pos_weight.shape == (1,)
        assert pos_weight.item() > 0

    def test_batch_shape(self, dummy_csv, tmp_path):
        train_loader, _, _ = get_dataloaders(
            csv_path=dummy_csv,
            batch_size=16,
            test_size=0.2,
            seed=42,
            scaler_save_path=str(tmp_path / "scaler.joblib"),
        )
        x, y = next(iter(train_loader))
        assert x.shape[0] == 16
        assert x.shape[1] == 30
        assert y.shape[0] == 16

    def test_scaler_saved(self, dummy_csv, tmp_path):
        scaler_path = str(tmp_path / "scaler.joblib")
        get_dataloaders(
            csv_path=dummy_csv,
            batch_size=16,
            scaler_save_path=scaler_path,
        )
        assert os.path.isfile(scaler_path)

    def test_train_val_split_ratio(self, dummy_csv, tmp_path):
        train_loader, val_loader, _ = get_dataloaders(
            csv_path=dummy_csv,
            batch_size=16,
            test_size=0.3,
            seed=42,
            scaler_save_path=str(tmp_path / "scaler.joblib"),
        )
        total = len(train_loader.dataset) + len(val_loader.dataset)
        val_ratio = len(val_loader.dataset) / total
        assert 0.25 < val_ratio < 0.35
