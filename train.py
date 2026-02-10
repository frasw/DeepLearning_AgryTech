"""
TRAINING SCRIPT (Custom CNN)
============================
This script handles the full training lifecycle of the Custom CNN model.
It performs the following steps:
1. Loads the dataset (Train/Validation/Test splits).
2. Initializes the CustomCNN architecture.
3. Executes the training loop with Backpropagation.
4. Validates the model (using the helper function in utils) 
   at the end of each epoch to monitor overfitting.
5. Saves the final trained weights to the 'saved_models' directory.

Author: Francesco Simbola
"""

import os
import torch
import torch.nn as nn
import torch.optim as opt
from tqdm import tqdm # Progress bar library
from utils.data_loader import get_data_loaders
from models.CNN_model_custom import CustomCNN

# Import the shared validation function
from utils.training_utils import validate

# --- 1. HYPERPARAMETERS & SETUP ---
# Training configurations
LEARNING_RATE = 0.001
NUM_EPOCHS = 10         # Set to 10 for full training (1 for testing)
BATCH_SIZE = 32         # Optimized batch size for this hardware (RTX 4060)

# Paths
WEIGHTS_SAVE_PATH = "saved_models/custom_cnn_tomato.pth"

# Device Configuration (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

def train_model():
    """
    Main execution function.
    Initializes the model, loss function, optimizer, and runs the training epochs.
    """
    # 1. Data Loading
    print("Loading dataset...")
    # We ignore 'test_loader' here as it's used only for final evaluation
    train_loader, val_loader, _, classes = get_data_loaders(BATCH_SIZE)

    # 2. Model Initialization
    print(f"Initializing CustomCNN for {len(classes)} classes...")
    model = CustomCNN(num_classes=len(classes))
    model = model.to(device) # Move model to GPU/CPU

    # 3. Loss Function & Optimizer
    # CrossEntropyLoss combines LogSoftmax and NLLLoss (standard for classification)
    criterion = nn.CrossEntropyLoss()
    
    # Adam optimizer usually converges faster than SGD for this task
    optimizer = opt.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 2. TRAINING LOOP ---
    print("\nStarting training...")

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

        # Set model to Training Mode (Enables Dropout & BatchNorm updates)
        model.train()

        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        # Iterate over batches
        # tqdm wraps the loader to show a progress bar in the terminal
        for images, labels in tqdm(train_loader, desc = "Training Phase"):

            # A. Move data to target device
            images, labels = images.to(device), labels.to(device)

            # B. Zero Gradients
            # Clears old gradients from the previous step to prevent accumulation
            optimizer.zero_grad()

            # C. Forward Pass (Prediction)
            # The model predicts the output for the current batch
            outputs = model(images)

            # D. Compute Loss
            # Calculates the difference between predictions and actual labels
            loss = criterion(outputs, labels)

            # E. Backward Pass (Backpropagation)
            # Computes the gradient of the loss with respect to model parameters
            loss.backward()

            # F. Optimization Step
            # Updates the weights using the computed gradients
            optimizer.step()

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

        # --- VALIDATION PHASE ---
        # Check performance on unseen data after each epoch
        validate(model, val_loader, criterion, device)

    print("\nTraining completed successfully.")
    
    # --- 3. SAVE MODEL ---
    # Create directory if it doesn't exist
    os.makedirs("saved_models", exist_ok=True)
    
    # Save the learned parameters (weights)
    torch.save(model.state_dict(), WEIGHTS_SAVE_PATH)
    print(f"Model weights saved to: '{WEIGHTS_SAVE_PATH}'")
    

if __name__ == "__main__":
    train_model()