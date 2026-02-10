"""
TRAINING UTILITIES
==================
Helper functions for training and evaluation loops.
This module prevents code duplication between different training scripts.

Author: Francesco Simbola
"""

import torch

def validate(model, loader, criterion, device):
    """
    Evaluates the model on a validation set.
    
    Args:
        model: The PyTorch model to evaluate.
        loader: DataLoader for the validation set.
        criterion: Loss function (e.g., CrossEntropyLoss).
        device: The computing device (CPU or CUDA).
        
    Returns:
        avg_loss (float): Average loss over the dataset.
        accuracy (float): Accuracy percentage (0.0 to 1.0).
    """
    # Set model to Evaluation Mode
    # This is crucial: it disables Dropout and uses moving averages for BatchNorm
    model.eval()
    
    val_loss = 0.0
    correct = 0
    total = 0
    
    # Disable gradient calculation to save memory and computation
    with torch.no_grad():
        for images, labels in loader:
            # Move data to the same device as the model
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Accumulate metrics
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    # Calculate averages
    avg_loss = val_loss / len(loader.dataset)
    accuracy = correct / total
    
    print(f"Val Loss:   {avg_loss:.4f} | Val Acc:   {accuracy:.4f}")
    
    return avg_loss, accuracy