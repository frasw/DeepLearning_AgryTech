"""
XAI VISUALIZATION SCRIPT (Feature Maps)
=======================================
This script applies Explainable AI (XAI) techniques to visualize the internal
activations of the first convolutional layer of the Custom CNN.

It helps in understanding "what the model sees" by plotting:
1. The original input image (normalized back to RGB).
2. The 32 feature maps produced by the first Conv2d layer.

This visualization confirms whether the model focuses on relevant features 
(e.g., edges, lesions) or background noise.

Author: Francesco Simbola
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os

from models.CNN_model_custom import CustomCNN
from utils.data_loader import get_data_loaders

# --- 1. CONFIGURATION ---
# Path to the trained Custom CNN weights
MODEL_PATH = "saved_models/custom_cnn_tomato_32_Best.pth"
OUTPUT_DIR = "results"
OUTPUT_FILENAME = "feature_maps_final.png"

# Device Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_image_for_plot(img_tensor):
    """
    Reverses the ImageNet normalization to display the image correctly.
    
    Args:
        img_tensor (torch.Tensor): Normalized input image [C, H, W]
    Returns:
        np.array: RGB image ready for matplotlib [H, W, C]
    """

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    # Convert to numpy and transpose from (C, H, W) to (H, W, C)
    img = img_tensor.cpu().numpy().transpose((1, 2, 0))

    # Denormalize: img = (img * std) + mean
    img = std * img + mean

    # Clip values to valid range [0, 1] to avoid artifacts
    img = np.clip(img, 0, 1)

    return img

def visualize_feature_maps():
    """
    Main function to extract and plot feature maps.
    """

    # 1. Load Data
    print("Loading test data...")

    # We use batch_size=1 to inspect a single image
    _, _, test_loader, classes = get_data_loaders(batch_size_def=1)
    
    # Extract the first image from the test set
    dataiter = iter(test_loader)
    images, labels = next(dataiter)

    original_image = images[0]
    label_idx = labels[0].item()

    # Clean class name for display
    class_name = classes[label_idx].replace("Tomato___", "")
    print(f"Selected Image Class: {class_name}")

    # 2. Load Model
    print(f"Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Weights file not found at {MODEL_PATH}")
        return
    
    model = CustomCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # 3. Register Hook
    # We attach a hook to the first Conv2d layer to capture its output
    feature_maps = []
    
    def hook_fn(module, input, output):
        feature_maps.append(output)
    
    # Find the first Convolutional Layer
    target_layer = None

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
            print(f"Hook attached to layer: {name}")
            break
    
    if target_layer is None:
        print("Error: No Conv2d layer found in the model.")
        return

    # Attach the hook at founded layer
    handle = target_layer.register_forward_hook(hook_fn)

    # 4. Forward Pass
    images = images.to(DEVICE)
    with torch.no_grad():
        model(images)
    
    # Clean up: Remove hook
    handle.remove()

    # 5. Visualization
    # The output is a tensor [Batch, Channels, Height, Width] -> [1, 32, 224, 224]
    activation = feature_maps[0][0]
    num_filters = activation.shape[0] # Should be 32
    
    print(f"Visualizing {num_filters} feature maps...")

    # Create figure layout
    fig = plt.figure(figsize=(20, 8))
    
    # GridSpec: 4 rows, 11 columns (3 cols for input image, 8 cols for filters)
    gs = gridspec.GridSpec(4, 11, figure=fig)
    
    # A. Plot Original Image (Left side)
    ax_orig = fig.add_subplot(gs[:, 0:3]) # Takes columns 0 to 2
    ax_orig.imshow(normalize_image_for_plot(original_image))
    ax_orig.set_title(f"INPUT IMAGE\nClass: {class_name}", fontsize=14, fontweight='bold')
    ax_orig.axis('off')
    
    # B. Plot Filters (Right side)
    for i in range(num_filters):
        row = i // 8
        col = i % 8
        
        # Position in grid: start from column index 3 (to avoid overlapping input image)
        ax = fig.add_subplot(gs[row, col + 3])
        
        filter_img = activation[i].cpu().numpy()
        ax.imshow(filter_img, cmap='viridis') # Viridis colormap highlights activation intensity
        ax.axis('off')

    # Save Result
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    full_output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    plt.savefig(full_output_path)

    print(f"Visualization saved to '{full_output_path}'")
    plt.show()


if __name__ == "__main__":
    visualize_feature_maps()