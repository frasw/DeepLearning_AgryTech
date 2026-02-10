"""
TRANSFER LEARNING SCRIPT (ResNet-18)
====================================
This script implements a Transfer Learning approach using a pre-trained ResNet-18.
The strategy involves:
1. Loading the ResNet-18 architecture with ImageNet weights.
2. Freezing the convolutional base (feature extractor).
3. Replacing the final Fully Connected layer (Head).
4. Fine-tuning only the new head on the Tomato dataset.

Author: Francesco Simbola
"""

import os
import torch
import torch.nn as nn
import torch.optim as opt
from torchvision import models # Libreria che contiene i modelli famosi (ResNet, VGG, AlexNet...)
from tqdm import tqdm
from utils.data_loader import get_data_loaders

# Import the shared validation function
from utils.training_utils import validate

# --- 1. HYPERPARAMETERS & SETUP ---
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
BATCH_SIZE = 64

# Paths
WEIGHTS_SAVE_PATH = "saved_models/resnet18_tomato_transfer.pth"

# Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running Transfer Learning on: {device}")

def build_resnet18_transfer(num_classes):
    """
    Modifies a pre-trained ResNet-18 for the specific classification task.
    """
    
    # Download Model
    print("Downloading ResNet-18 (ImageNet weights)...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze Base Layers
    for param in model.parameters():
        param.requires_grad = False # False -> "Don't Compute gradients, don't update this weight"

    # Replace Classifier Head
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

def train_transfer_model():
    """
    Main execution function for Transfer Learning training.
    """

    # 1. Data Loading
    print("Loading dataset...")
    train_loader, val_loader, test_loader, classes = get_data_loaders(batch_size_def = BATCH_SIZE)
    
    # 2. Model Construction
    print(f"Building Transfer Learning model for {len(classes)} classes...")
    model = build_resnet18_transfer(num_classes=len(classes))
    model = model.to(device)

    # 3. Setup
    criterion = nn.CrossEntropyLoss()

    # Optimize ONLY the new head
    optimizer = opt.Adam(model.fc.parameters(), lr = LEARNING_RATE)

    # --- 4. TRAINING LOOP ---
    print(f"\nStarting training for {NUM_EPOCHS} epochs...")
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        model.train() # Necessary for Dropout/BatchNorm logic
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        for images, labels in tqdm(train_loader, desc = "Training Phase"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()       # Pulisci i gradienti vecchi
            outputs = model(images)     # Forward (The freezed parts extracts features, the head classificate them)
            loss = criterion(outputs, labels) # Compute error
            loss.backward()             # Backward (Compute gradients ONLY for head)
            optimizer.step()            # Update ONLY head weights
            
            # G. Metrics Tracking
            # Multiply by batch size to get total loss for this batch
            running_loss += loss.item() * images.size(0)

            # Get the predicted class (index with highest probability)
            _, predicted = torch.max(outputs, 1)
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()

        # Calculate epoch metrics
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct_preds / total_preds

        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")
        
        # Validation Phase (using shared util)
        validate(model, val_loader, criterion, device)

    print("\nTransfer Learning completed.")

    # 5. Save Model
    # Create directory if it doesn't exist
    os.makedirs("saved_models", exist_ok=True)

    # Save the learned parameters (weights)
    torch.save(model.state_dict(), WEIGHTS_SAVE_PATH)
    print(f"Model saved to: '{WEIGHTS_SAVE_PATH}'")


if __name__ == "__main__":
    train_transfer_model()