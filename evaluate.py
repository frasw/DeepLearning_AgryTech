"""
EVALUATION SCRIPT
=================
This script assesses the performance of trained models on the Validation Set.
It performs the following tasks:
1. Loads the trained weights for both Custom CNN and ResNet-18.
2. Generates predictions on unseen data.
3. Computes classification metrics (Precision, Recall, F1-Score).
4. Plots and saves Confusion Matrices to the 'results' directory.

Author: Francesco Simbola
"""

import os
import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import numpy as np
from tqdm import tqdm

# Local Imports
from utils.data_loader import get_data_loaders
from models.CNN_model_custom import CustomCNN

# --- 1. CONFIGURATION ---
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths to trained weights
CUSTOM_CNN_WEIGHTS = "saved_models/custom_cnn_tomato_32_Best.pth"
TL_CNN_WEIGHTS = "saved_models/resnet18_tomato_transfer.pth"

# Output directory for graphs and reports
RESULTS_DIR = "results"
CUSTOM_REPORT = "report_custom.txt"


def load_custom_model(path, num_classes):
    """
    Reconstructs the CustomCNN architecture and loads trained weights.
    """

    print(f"Loading Custom CNN from: {path}")
    model = CustomCNN(num_classes=num_classes)

    # Loading weigths from .pth file
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() # IMPORTANT: Disables Dropout/BatchNorm for inference

    return model

def load_transfer_model(path, num_classes):
    """
    Reconstructs the modified ResNet-18 architecture and loads trained weights.
    """    
    
    print(f"Loading ResNet-18 from: {path}")
    
    # 1. Recreate the architecture used during training
    model = models.resnet18(weights=None) # No need to download ImageNet weights
    num_ftrs = model.fc.in_features

    # Replace the head with the correct number of classes
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    # 2. Load the state dictionary
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    return model

def get_predictions(model, loader):
    """
    Runs inference on the entire dataset and collects predictions.
    Returns:
        y_true: Array of actual labels
        y_pred: Array of predicted labels
    """

    y_true = []
    y_pred = []
    
    print("Running inference...")

    with torch.no_grad(): # Disable gradient calculation for efficiency
        for images, labels in tqdm(loader, desc="Evaluating Phase"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE) # Etichette reali (numeri 0-9)
            
            # Forward pass
            outputs = model(images)
            
            # Get the class index with the highest probability
            _, predicted = torch.max(outputs, 1)
            
            # Move to CPU and store
            y_pred.extend(predicted.cpu().numpy())
            y_true.extend(labels.cpu().numpy())
            
    return np.array(y_true), np.array(y_pred)

def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    """
    Generates and saves a Confusion Matrix using Seaborn.
    """

    # Compute matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot setup
    plt.figure(figsize=(12, 10))
    
    # Heatmap configuration:
    # annot = True   : Show numbers in cells
    # fmt   = 'd'    : Integer formatting
    # cmap  = 'Blues': Blue color scale
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    
    plt.title(f'Confusion Matrix - {title}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right') # Rotate x-labels for readability

    plt.tight_layout()
    
    # Ensure output directory exists
    os.makedirs(RESULTS_DIR, exist_ok=True)
    full_path = os.path.join(RESULTS_DIR, filename)

    # Saving    
    plt.savefig(full_path)
    print(f"Graph saved to: {full_path}")
    plt.close()

def save_report(report_text, filename):
    """
    Saves the classification report text to a file.
    """

    os.makedirs(RESULTS_DIR, exist_ok=True)
    full_path = os.path.join(RESULTS_DIR, filename)

    with open(full_path, "w") as f:
        f.write(report_text)

    print(f"Report saved to: {full_path}")

def main():
    # 1. Load Data
    # We use the Validation Set to evaluate performance on unseen data
    print("Initializing Data Loaders...")
    _, val_loader, _, class_names = get_data_loaders(batch_size_def = BATCH_SIZE)
    
    # Clean class names for better plotting (remove 'Tomato___' prefix)
    clean_class_names = [c.replace('Tomato___', '') for c in class_names]
    print(f"Classes detected: {len(clean_class_names)}")

    # --- EVALUATION 1: CUSTOM CNN ---
    print("\n--- EVALUATING CUSTOM CNN ---")
    if os.path.exists(CUSTOM_CNN_WEIGHTS):
        try:
            custom_model = load_custom_model(CUSTOM_CNN_WEIGHTS, len(class_names))
            y_true, y_pred = get_predictions(custom_model, val_loader)
            
            # Text Report (Precision, Recall, F1)
            print("\nClassification Report (Custom CNN):")
            report_custom = classification_report(y_true, y_pred, target_names = clean_class_names)
            print(report_custom)
            save_report(report_custom, CUSTOM_REPORT)
            
            # Graphical Matrix
            plot_confusion_matrix(y_true, y_pred, clean_class_names, 
                                  "Custom CNN", "confusion_matrix_custom.png")

        except Exception as e:
            print(f"Error evaluating Custom CNN: {e}")
    
    else:
        print(f"WARNING: Weights file not found at {CUSTOM_CNN_WEIGHTS}")


    # --- EVALUATION 2: TRANSFER LEARNING (RESNET18) ---
    print("\n--- EVALUATING RESNET-18 ---")
    if os.path.exists(TL_CNN_WEIGHTS):
        try:
            resnet_model = load_transfer_model(TL_CNN_WEIGHTS, len(class_names))
            y_true_res, y_pred_res = get_predictions(resnet_model, val_loader)
            
            # Text Report
            print("\nClassification Report (ResNet-18):")
            report_resnet = classification_report(y_true_res, y_pred_res, target_names = clean_class_names)
            print(report_resnet)
            save_report(report_resnet, "report_resnet.txt")
            
            # Graphical Matrix
            plot_confusion_matrix(y_true_res, y_pred_res, clean_class_names, 
                                  "ResNet-18 Transfer Learning", "confusion_matrix_resnet.png")
            
        except Exception as e:
            print(f"Error evaluating ResNet-18: {e}")

    else:
        print(f"WARNING: Weights file not found at {TL_CNN_WEIGHTS}")

if __name__ == "__main__":
    main()