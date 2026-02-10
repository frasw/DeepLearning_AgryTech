"""
COMPARATIVE XAI ANALYSIS SCRIPT
===============================
This script performs targeted feature map visualization for specific "problematic" classes.
It is designed to investigate classification ambiguity by comparing how the model 
perceives visually similar classes (e.g., 'Spider Mites' vs 'Target Spot').

Key Features:
1. Iterates through a predefined list of target classes.
2. Searches the Test Set for the first occurrence of each target.
3. Generates side-by-side visualizations (Input Image + Feature Maps).
4. Saves the results to the 'results' directory for comparative analysis.

Author: Francesco Simbola
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from models.CNN_model_custom import CustomCNN
from utils.data_loader import get_data_loaders

# --- 1. CONFIGURATION ---
CUSTOM_CNN_WEIGHTS = "saved_models/custom_cnn_tomato_32_Best.pth"
OUTPUT_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# List of targets to analyze
# Format: (Dataset_Class_Name, Output_Filename, Plot_Title)
TARGETS = [
    (
        "Tomato___Spider_mites Two-spotted_spider_mite", 
        "feature_maps_spider_mites.png",
        "AMBIGUOUS CASE: Spider Mites"
    ),
    (
        "Tomato___Target_Spot", 
        "feature_maps_target_spot.png",
        "AMBIGUOUS CASE: Target Spot"
    )
]

def normalize_image_for_plot(img_tensor):
    """
    Reverses ImageNet normalization for visualization.
    Args:
        img_tensor: Normalized tensor [C, H, W]
    Returns:
        np.array: RGB image [H, W, C] in range [0, 1]
    """

    # Resest colors in himan visible range
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = img_tensor.cpu().numpy().transpose((1, 2, 0)) # From (C,H,W) to (H,W,C)
    img = std * img + mean # Un-normalize
    img = np.clip(img, 0, 1)

    return img

def process_single_class(model, test_loader, classes, target_class_name, output_filename, title_text):
    """
    Core function: Searches for a specific class, extracts features, and saves the plot.
    """

    print(f"\n--- Elaborazione classe: {target_class_name} ---")
    
    # 1. Search for the image in the loader
    found_image = None
    found_label = None
    
    # Iterate through the loader until we find the target class
    for images, labels in test_loader:

        # Batch size is 1, so we check index 0
        current_idx = labels[0].item()
        current_class = classes[current_idx]
        
        if current_class == target_class_name:
            found_image = images[0]
            found_label = current_idx
            print("Image found!")
            break
    
    if found_image is None:
        print(f"WARNING: No image found for class {target_class_name}")
        return

    original_image = found_image
    class_name_clean = classes[found_label].replace("Tomato___", "")

    # 2. Setup Hooks (Feature Extraction)
    feature_maps = []
    
    def hook_fn(module, input, output):
        feature_maps.append(output)
    
    # Automatically find the first Conv2d layer
    target_layer = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
            break
    
    if target_layer is None:
        print("Error: No Conv2d layer found.")
        return

    # Attach the hook
    handle = target_layer.register_forward_hook(hook_fn)

    # 3. Forward Pass
    input_tensor = original_image.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        model(input_tensor)
    
    # Clean up hook
    handle.remove()

    # 4. Visualization
    activation = feature_maps[0][0]
    num_filters = activation.shape[0]
    
    fig = plt.figure(figsize=(20, 8))

    # GridSpec: 4 rows, 11 columns
    gs = gridspec.GridSpec(4, 11, figure=fig) 
    
    # Plot Original Image (Left - 3 columns)
    ax_orig = fig.add_subplot(gs[:, 0:3]) # Prendi tutte le righe e le prime 3 colonne, crea il riquadro grande a sinistra
    ax_orig.imshow(normalize_image_for_plot(original_image))
    ax_orig.set_title(f"{title_text}\n({class_name_clean})", fontsize=14, fontweight='bold', color='red')
    ax_orig.axis('off')
    
    # Plot Filters (Right - 8 columns)
    for i in range(num_filters):
        row = i // 8
        col = i % 8
        ax = fig.add_subplot(gs[row, col + 3])

        filter_img = activation[i].cpu().numpy()
        ax.imshow(filter_img, cmap='viridis')
        ax.axis('off')

    plt.suptitle(f"Feature Map Analysis: {class_name_clean}", fontsize=18)
    plt.tight_layout()
    
    # Save Output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    full_output_path = os.path.join(OUTPUT_DIR, output_filename)
    plt.savefig(full_output_path)

    print(f"Saved: {full_output_path}")
    plt.close() # Free memory

def main():
    print("Initializing Data Loaders...")

    # Load dataset once (Batch size 1 to iterate image by image)
    _, _, test_loader, classes = get_data_loaders(batch_size_def=1)

    print("Loading Model...")
    model = CustomCNN(num_classes=len(classes))
    
    # Check path existence
    if not os.path.exists(CUSTOM_CNN_WEIGHTS):
        print(f"ERROR: Weights file not found at {CUSTOM_CNN_WEIGHTS}")
        return

    model.load_state_dict(torch.load(CUSTOM_CNN_WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # --- PROCESS TARGETS ---
    for target_class, filename, title in TARGETS:
        # Note: We iterate the same loader multiple times. 
        # Since it's a generator, ideally we should re-instantiate it or reset it, 
        # but for small validation sets, iterating a fresh loop usually works fine 
        # as get_data_loaders returns a fresh DataLoader object.
        process_single_class(model, test_loader, classes, target_class, filename, title)

    print("\nBatch generation completed.")

if __name__ == "__main__":
    main()