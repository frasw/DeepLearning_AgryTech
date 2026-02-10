# 🍅 Tomato Disease Classification using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Project Overview
This project focuses on the automated diagnosis of Tomato Leaf Diseases using **Convolutional Neural Networks (CNNs)**. Developed as part of a Master's degree course in Deep Learning, it compares two distinct approaches to solve the classification problem on the **Plant Village Dataset** (10 classes):

1.  **Custom CNN (Learning from Scratch):** A specialized architecture designed and trained entirely on the specific domain.
2.  **ResNet-18 (Transfer Learning):** A pre-trained model adapted via Feature Extraction (Freezing) strategy.

The project goes beyond simple metrics, incorporating **Explainable AI (XAI)** techniques to visualize feature maps and understand the model's "vision".

---

## Key Results
Contrary to standard expectations, the lightweight Custom CNN slightly outperformed the pre-trained ResNet-18 in terms of pure accuracy, showing better discrimination capabilities on visually similar classes (e.g., *Target Spot* vs. *Spider Mites*).

| Model Architecture | Accuracy (Val) | Training Time (per epoch) | VRAM Usage | Strategy |
| :--- | :---: | :---: | :---: | :--- |
| **Custom CNN** | **93.06%** | ~1m 50s | 3.5 GB | Full Training |
| **ResNet-18** | 91.10% | **~1m 10s** | **1.9 GB** | Transfer Learning (Frozen) |

### Model Interpretability (XAI)
The project includes a visualization module (`visualize_layers.py`) to extract feature maps from the convolutional layers. This proves that the model learns to identify specific morphological features (lesions, spots) rather than background noise.

#### 1. Feature Extraction (General)
The image below shows how the **Custom CNN** activates on a *Bacterial Spot* leaf.
* **Edge Detectors:** Filters activating on the leaf's outline.
* **Spot Detectors:** Filters highlighting the necrotic lesions (yellow/bright spots).

![Feature Maps Visualization](results/feature_maps_final.png)
*Fig 1: Layer 1 activations showing morphological feature extraction.*

#### 2. Visual Ambiguity Analysis (Spider Mites vs Target Spot)
A key challenge was distinguishing between *Spider Mites* and *Target Spot*. The visualization reveals why: both classes produce "noisy", dotted activation patterns in the early layers, lacking distinct geometric shapes. This visual similarity explains the higher confusion rate between these two classes in the ResNet model.

| **Spider Mites (Parasite)** | **Target Spot (Fungus)** |
| :---: | :---: |
| ![Spider Mites](results/feature_maps_spider_mites.png) | ![Target Spot](results/feature_maps_target_spot.png) |
| *Texture-based activation (micro-lesions)* | *Similar dotted pattern causing ambiguity* |

---

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/INSERT_YOUR_USERNAME/DeepLearning_AgryTech.git](https://github.com/INSERT_YOUR_USERNAME/DeepLearning_AgryTech.git)
cd DeepLearning_AgryTech
```

### 2. Create Virtual Environment
It is recommended to use a virtual environment to manage dependencies
Windows:
```bash
python -m venv venv
.\venv\Scripts\activate
```

Mac/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the requirements file.
```bash
pip install -r requirements.txt
```

(Note: If you have a dedicated NVIDIA GPU, ensure you have installed the correct CUDA version of PyTorch compatible with your drivers).

## Usage

### 1. Training
To train the models, run the main training script. You can switch between architecture in the configuration.
```bash
python train.py
```

Artifacts: The script saves the best weights as .pth files (e.g., custom_cnn_tomato.pth).

### 2. Evaluation
To generate the Confusion Matrix and Classification Report on the validation set:
```bash
python evaluate.py
```

This will generate confusion_matrix_custom.png and confusion_matrix_resnet.png.

## 3. Visualization (XAI)
To peek into the neural network's "brain" and see how it processes an image:
```bash
python visualize_layers.py
```

## 📂 Project Structure

The project is organized to separate model logic, data handling, and execution scripts.

```text
DeepLearning_AgryTech/
├── data/                       # Contains the Plant Village dataset (Tomato subset)
├── docs/                       # Project documentation and the final PDF Report
├── models/                     # Neural Network Architectures
│   └── CNN_model_custom.py     # Definition of the Custom CNN class (Layers & Forward pass)
├── utils/                      # Helper modules
│   ├── data_loader.py          # Custom PyTorch Dataset class and DataLoader generation
│   ├── data_setup.py           # Utilities for data preparation
|   └── training_utils.py       # Utilities for validation phase
├── saved_models/               # Directory where trained model weights (.pth) are saved
├── results/                    # Generated outputs: Confusion Matrices, Feature Maps, Reports
├── train.py                    # Main script to train the Custom CNN model
├── transfer_learning.py        # Script to fine-tune the ResNet-18 model
├── evaluate.py                 # Loads trained models to generate metrics and confusion matrices
├── visualize_layers.py         # XAI script: Visualizes feature maps for interpretability
├── requirements.txt            # List of python dependencies
└── README.md                   # Project Overview

## Author
Francesco Simbola

Master's Student in Computer Science / Artificial Intelligence