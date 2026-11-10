import torch
import torch.nn as nn
import torch.optim as optim
from model import FraudDetectionMLP
from dataset import get_dataloaders

def train_model():
    # Setup device (utilizes GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing training pipeline on device: {device}")
    
    # Load data
    csv_path = "creditcard.csv"  # Update with your actual CSV path
    train_loader, val_loader, pos_weight = get_dataloaders(csv_path, batch_size=256)
    pos_weight = pos_weight.to(device)
    
    # Instantiate model
    model = FraudDetectionMLP(input_dim=30).to(device)
    
    # Loss, Optimizer, and Scheduler
    # pos_weight penalizes false negatives heavily to compensate for rare fraud cases
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    epochs = 15
    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item() * features.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # --- Validation Phase ---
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
        
        print(f"Epoch [{epoch+1}/{epochs:02d}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Save model weights
    torch.save(model.state_dict(), "fraud_mlp_weights.pt")
    print("Training finished successfully. Weights saved to 'fraud_mlp_weights.pt'.")

if __name__ == "__main__":
    train_model()


    