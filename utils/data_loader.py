"""
DATA LOADER MODULE
==================
Handles data preprocessing, augmentation, and loading for the Tomato Disease dataset.

Features:
1. Defines image transformations (Resize, Normalization, Augmentation for training).
2. Loads datasets using torchvision's ImageFolder structure.
3. Returns PyTorch DataLoaders for Train, Validation, and Test sets.

Author: Francesco Simbola
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- CONSTANTS ---
IMAGE_SIZE = 224
DEFAULT_DATA_DIR = "data/tomato_dataset" # Default path relative to project root

# ImageNet Statistics (Mean and Std Dev) for normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_data_loaders(batch_size_def=32, data_dir=DEFAULT_DATA_DIR):
    """
    Prepares and returns DataLoaders for the dataset.

    Args:
        batch_size (int): Number of images per batch.
        data_dir (str): Path to the dataset root directory containing 'train', 'valid', 'test'.

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """

    # 0. Path Validation
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'valid')
    test_dir = os.path.join(data_dir, 'test')

    for path in [train_dir, valid_dir, test_dir]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Critical Error: Directory not found at {path}. Check your dataset structure.")
    
    # 1. DEFINE TRANSFORMS
    # Training: Augmentation + Normalization
    # We apply random flips and rotations to make the model robust to orientation
    data_transforms_train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),      # Randomly flip horizontally
        transforms.RandomRotation(10),          # Slight rotation (+/- 10 degrees)
        transforms.ToTensor(),                  # Convert image to Tensor [0, 1]
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD) # Normalize
    ])

    # Validation/Test: Resize + Normalization ONLY (No random augmentation!)
    data_transforms_val = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    # 2. CREATE DATASETS (ImageFolder)
    # ImageFolder expects: root/class_name/image.jpg
    print(f"Loading datasets from: {data_dir}")

    train_dataset = datasets.ImageFolder(train_dir, transform=data_transforms_train)
    valid_dataset = datasets.ImageFolder(valid_dir, transform=data_transforms_val)
    test_dataset = datasets.ImageFolder(test_dir, transform=data_transforms_val)
    
    train_dir = os.path.join(DEFAULT_DATA_DIR, 'train')
    valid_dir = os.path.join(DEFAULT_DATA_DIR, 'valid')
    test_dir = os.path.join(DEFAULT_DATA_DIR, 'test')

    # Retrieve class names (folder names)
    class_names = train_dataset.classes
    print(f"Classes found ({len(class_names)}): {class_names}")
    print(f"Dataset Split -> Train: {len(train_dataset)} | Valid: {len(valid_dataset)} | Test: {len(test_dataset)}")

    # 3. CREATE DATALOADERS
    # num_workers=0 is safer on Windows to avoid multiprocessing errors
    train_loader = DataLoader(train_dataset, batch_size=batch_size_def, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size_def, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_def, shuffle=False, num_workers=0)

    return train_loader, valid_loader, test_loader, class_names

# --- UNIT TEST ---
if __name__ == "__main__":
    try:
        print("--- TESTING DATA LOADER ---")
        train_dl, val_dl, test_dl, classes = get_data_loaders(batch_size_def=32)
        
        # Fetch one batch to verify shapes
        images, labels = next(iter(train_dl))
        
        print(f"\nBatch Shape Check:")
        print(f"Images: {images.shape} (Expected: [32, 3, 224, 224])")
        print(f"Labels: {labels.shape} (Expected: [32])")

        print("\nSUCCESS: Data Loader is working correctly.")
        
    except Exception as e:
        print(f"\nERROR: {e}")