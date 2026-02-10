"""
CUSTOM CNN ARCHITECTURE
=======================
Defines the convolutional neural network architecture built from scratch.

Architecture Overview:
- Input: RGB Images (3 channels, 224x224 pixels)
- Feature Extractor: 4 Convolutional Blocks (Conv2d -> BatchNorm -> ReLU -> MaxPool)
- Classifier (Head): Flatten -> Dense (512) -> Dropout -> Output (num_classes)

Author: Francesco Simbola
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        
        # --- BLOCK 1: Low-Level Feature Extraction ---
        # Input: (Batch, 3, 224, 224)
        # Conv2d: 3 input channels -> 32 output filters. Kernel 3x3, Padding 1 (preserves size)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)   # Normalizes output for training stability
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) # Downsampling: Halves dimensions (224 -> 112)

        # --- BLOCK 2 ---
        # Input: (Batch, 32, 112, 112) -> Output: (Batch, 64, 56, 56)
        # Filter count doubled (32 -> 64) to capture more complex patterns
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # --- BLOCK 3 ---
        # Input: (Batch, 64, 56, 56) -> Output: (Batch, 128, 28, 28)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # --- BLOCK 4 (High-Level Features) ---
        # Input: (Batch, 128, 28, 28) -> Output: (Batch, 256, 14, 14)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # --- CLASSIFICATORE (Testa della rete) ---
        # --- CLASSIFIER HEAD ---
        # Current Tensor Shape: (Batch, 256, 14, 14)
        # Flattening: 256 channels * 14 width * 14 height = 50,176 input neurons
        self.flatten_dim = 256 * 14 * 14
        
        self.fc1 = nn.Linear(self.flatten_dim, 512) # First Dense Layer
        self.dropout = nn.Dropout(0.5)              # Drops 50% of neurons to prevent overfitting
        self.fc2 = nn.Linear(512, num_classes)      # Final Output Layer (Logits)

    def forward(self, x):
        """
        Defines the forward pass (data flow) through the network.
        """
        
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)   # Non-linear activation
        x = self.pool(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Flattening & Classification
        x = x.view(-1, self.flatten_dim) # Flatten: (Batch, 50176)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)              # Apply Dropout before the final layer
        x = self.fc2(x)                  # Output logits (No Softmax, CrossEntropy handles it)
        
        return x

# Quick logic test (Runs only if executed directly)
if __name__ == "__main__":
    model = CustomCNN(num_classes=10)

    # Create a dummy batch: 1 image, 3 channels, 224x224
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    
    print(f"Architecture Test - Output shape: {output.shape}") # Expected: [1, 10]
    print("CustomCNN defined successfully.")