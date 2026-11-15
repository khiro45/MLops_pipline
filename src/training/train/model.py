import torch
import torch.nn as nn

class FraudDetectionMLP(nn.Module):
    def __init__(self, input_dim: int = 30):
        super(FraudDetectionMLP, self).__init__()
        
        self.net = nn.Sequential(
            # First Hidden Layer
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Second Hidden Layer
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Third Hidden Layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Output Layer (Raw logits for BCEWithLogitsLoss)
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


    