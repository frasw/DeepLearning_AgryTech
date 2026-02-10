"""
DATA SETUP SCRIPT
=================
Utilities to automatically download and extract the dataset from Kaggle.

Prerequisites:
1. 'kaggle' library installed (pip install kaggle).
2. A valid 'kaggle.json' API token placed in the default configuration directory:
   - Windows: C:/Users/<User>/.kaggle/kaggle.json
   - Mac/Linux: ~/.kaggle/kaggle.json

Author: Francesco Simbola
"""

import os
import sys

# Try importing kaggle to handle cases where it's not installed
try:
    import kaggle
except ImportError:
    print("Error: The 'kaggle' library is not installed.")
    print("Please run: pip install kaggle")
    sys.exit(1)

# --- CONFIGURATION ---
DATASET_NAME = "shylesh101/tomato-leaf-disease"

# We download directly into the folder expected by data_loader.py
TARGET_DIR = "data/tomato_dataset"

def download_data():
    """
    Authenticates with Kaggle and downloads the dataset.
    """

    print(f"--- DATASET SETUP ---")
    print(f"Target Directory: {os.path.abspath(TARGET_DIR)}")

    # Create directory if it doesn't exist
    if not os.path.exists(TARGET_DIR):
        print(f"Creating directory: {TARGET_DIR}")
        os.makedirs(TARGET_DIR, exist_ok=True)
    else:
        print(f"Directory '{TARGET_DIR}' already exists.")

        # Optional: Check if empty. If not, skip download
        if os.listdir(TARGET_DIR):
            print(f"Directory '{TARGET_DIR}' already exists and is not empty.")
            print("Skipping download to avoid duplicates.")
            return

    print("\n--- DOWNLOAD ATTEMPT ---")

    print(f"\nAttempting to download: {DATASET_NAME}...")
    print("Please wait, this may take a while depending on your connection...")

    try:
        # Authenticate using the local kaggle.json file
        kaggle.api.authenticate()
        print("Kaggle authentication successful.")

        # Download and Unzip
        kaggle.api.dataset_download_files(DATASET_NAME, path=TARGET_DIR, unzip=True)
        print("Download and extraction completed successfully!")

    except Exception as e:
        print("\n!!! ERROR !!!")
        print(f"Failed to download dataset: {e}")
        print("-" * 50)
        print("Troubleshooting:")
        print("1. Ensure 'kaggle.json' is in your user directory (.kaggle folder).")
        print("2. Check your internet connection.")
        print("3. Verify the dataset name is correct on Kaggle.")
        print("-" * 50)
        
if __name__ == "__main__":
    download_data()

    # Final verification
    if os.path.exists(TARGET_DIR):
        print("\n--- DOWNLOAD VERIFICATION ---")
        files = os.listdir(TARGET_DIR)
        print(f"Files/Folders found in '{TARGET_DIR}':")
        print(files[:10]) # Print only first 10 to avoid spamming
    else:
        print("\nWarning: Target directory is still empty or missing.")
