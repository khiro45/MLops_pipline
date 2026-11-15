import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class CreditCardDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

def get_dataloaders(csv_path: str, batch_size: int = 256, test_size: float = 0.2, seed: int = 42):
    df = pd.read_csv(csv_path)
    
    # Separate features and target
    X = df.drop(columns=['Class']).values
    y = df['Class'].values
    
    # Stratified split to preserve the tiny ratio of fraud cases in validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    
    # Standardize Time (index 0) and Amount (index 29)
    scaler = StandardScaler()
    cols_to_scale = [0, 29]
    X_train[:, cols_to_scale] = scaler.fit_transform(X_train[:, cols_to_scale])
    X_val[:, cols_to_scale] = scaler.transform(X_val[:, cols_to_scale])
    
    # Create Datasets
    train_dataset = CreditCardDataset(X_train, y_train)
    val_dataset = CreditCardDataset(X_val, y_val)
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Compute positive weight for BCEWithLogitsLoss (handles extreme class imbalance)
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32)
    
    return train_loader, val_loader, pos_weight