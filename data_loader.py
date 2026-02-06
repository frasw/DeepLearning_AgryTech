import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Costanti
IMAGE_SIZE = 224
DATA_DIR = "data/tomato_dataset" # Percorso della cartella scaricata

def get_data_loaders(batch_size_def=32):
    """
    Questa funzione prepara i generatori di dati (DataLoader) per Train, Val e Test.
    Restituisce: train_loader, val_loader, test_loader, class_names
    """
    
    # 1. DEFINIZIONE TRASFORMAZIONI
    # Train: Augmentation + Normalization
    data_transforms_train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # è una tupla ((H, W))
        transforms.RandomHorizontalFlip(),           # Ribalta a caso orizzontalmente
        transforms.RandomRotation(10),               # Ruota a caso leggermente (+/- 10 gradi)
        transforms.ToTensor(),                       # Da immagine a Tensore (0-1)
        transforms.Normalize([0.485, 0.456, 0.406], 
                             [0.229, 0.224, 0.225])  # Statistiche ImageNet
    ])

    # Valid/Test: Solo Resize + Normalization (Nessuna modifica casuale!)
    data_transforms_val = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                             [0.229, 0.224, 0.225])
    ])

    # 2. CREAZIONE DEI DATASET (ImageFolder)
    # ImageFolder si aspetta una struttura: root/classe_A/foto.jpg, root/classe_B/foto.jpg
    # Il dataset ha già le sottocartelle 'train', 'valid', 'test'
    
    train_dir = os.path.join(DATA_DIR, 'train')
    valid_dir = os.path.join(DATA_DIR, 'valid')
    test_dir = os.path.join(DATA_DIR, 'test')

    # Collego le trasformazioni alle cartelle
    train_dataset = datasets.ImageFolder(train_dir, transform=data_transforms_train)
    valid_dataset = datasets.ImageFolder(valid_dir, transform=data_transforms_val)
    test_dataset = datasets.ImageFolder(test_dir, transform=data_transforms_val)

    # Recupero dei nomi delle classi (per i grafici)
    class_names = train_dataset.classes
    print(f"Classi trovate: {class_names}")
    print(f"Immagini Train: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}")

    # 3. CREAZIONE DEI DATALOADER
    # num_workers=0 è più sicuro su Windows per evitare errori multiprocesso
    train_loader = DataLoader(train_dataset, batch_size=batch_size_def, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size_def, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_def, shuffle=False, num_workers=0)

    return train_loader, valid_loader, test_loader, class_names

if __name__ == "__main__":
    try:
        train_loader, val_loader, _, classes = get_data_loaders()
        
        # Prendo il primo batch per vedere se ha la forma giusta
        images, labels = next(iter(train_loader))
        
        print("\n--- TEST DATALOADER ---")
        print(f"Dimensione Batch Immagini: {images.shape}") 
        # Dovrebbe stampare: torch.Size([32, 3, 224, 224])
        # 32 foto, 3 canali (RGB), altezza 224, larghezza 224
        
        print(f"Dimensione Batch Etichette: {labels.shape}")
        # Dovrebbe stampare: torch.Size([32])
        
        print("Tutto ok! I dati sono pronti per la rete.")
        
    except Exception as e:
        print(f"Errore nel caricamento: {e}")
        print("Controlla che la cartella 'data/tomato_dataset' esista e contenga 'train', 'valid', 'test'.")