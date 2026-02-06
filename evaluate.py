import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import numpy as np
from tqdm import tqdm

# Importiamo le tue dipendenze
from data_loader import get_data_loaders
from CNN_model_custom import CustomCNN # Assicurati che il file si chiami così

# --- CONFIGURAZIONE ---
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = [
    'Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold', 
    'Septoria_leaf_spot', 'Spider_mites', 'Target_Spot', 
    'Yellow_Leaf_Curl', 'Mosaic_virus', 'Healthy'
]
# (Nota: Assicurati che l'ordine delle classi sia quello usato dal DataLoader. 
# Lo recupereremo dinamicamente per sicurezza).

# Nomi file con pesi salvati
CUSTOM_CNN_WEIGHTS = "custom_cnn_tomato_32_Best.pth"
TL_CNN_WEIGHTS = "resnet18_tomato_transfer.pth"

def load_custom_model(path, num_classes):
    """Ricostruisce la CustomCNN e carica i pesi salvati."""
    model = CustomCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() # IMPORTANTE: Disabilita Dropout per la valutazione
    return model

def load_transfer_model(path, num_classes):
    """Ricostruisce la ResNet18 modificata e carica i pesi salvati."""
    # 1. Ricreiamo l'architettura identica a quella usata nel training
    model = models.resnet18(weights=None) # Non serve scaricare i pesi, tanto li sovrascriviamo
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    # 2. Carichiamo i pesi dal file .pth
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def get_predictions(model, loader):
    """
    Passa tutto il dataset nel modello e raccoglie:
    - Tutte le predizioni (y_pred)
    - Tutte le etichette reali (y_true)
    """
    y_true = []
    y_pred = []
    
    print("Generazione predizioni in corso...")
    with torch.no_grad(): # Non calcoliamo gradienti (risparmia memoria e tempo)
        for images, labels in tqdm(loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE) # Etichette reali (numeri 0-9)
            
            # Forward pass
            outputs = model(images)
            
            # Otteniamo la classe con probabilità più alta
            _, predicted = torch.max(outputs, 1)
            
            # Spostiamo su CPU e aggiungiamo alla lista
            y_pred.extend(predicted.cpu().numpy())
            y_true.extend(labels.cpu().numpy())
            
    return np.array(y_true), np.array(y_pred)

def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    """
    Disegna e salva la Matrice di Confusione usando Seaborn.
    """
    # Calcolo della matrice
    cm = confusion_matrix(y_true, y_pred)
    
    # Setup del grafico
    plt.figure(figsize=(12, 10))
    
    # Heatmap
    # annot=True scrive i numeri nelle celle
    # fmt='d' formatta come interi
    # cmap='Blues' usa scala di blu
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    
    plt.title(f'Matrice di Confusione - {title}')
    plt.ylabel('Classe Reale (True Label)')
    plt.xlabel('Classe Predetta (Predicted Label)')
    plt.xticks(rotation=45, ha='right') # Ruota le etichette sotto per leggerle meglio
    
    # Salvataggio
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Grafico salvato: {filename}")
    plt.close()

def main():
    # 1. Carichiamo i dati (Usiamo il Validation Set per avere statistica solida)
    # Nota: get_data_loaders restituisce (train, val, test, classes)
    _, val_loader, _, class_names = get_data_loaders(batch_size_def=BATCH_SIZE)
    
    # Puliamo i nomi delle classi (tolgo "Tomato___") per leggere meglio i grafici
    clean_class_names = [c.replace('Tomato___', '') for c in class_names]
    print(f"Classi rilevate: {clean_class_names}")

    # --- ANALISI 1: CUSTOM CNN ---
    print("\n--- VALUTAZIONE CUSTOM CNN ---")
    try:
        custom_model = load_custom_model(CUSTOM_CNN_WEIGHTS, len(class_names))
        y_true, y_pred = get_predictions(custom_model, val_loader)
        
        # Report Testuale (Precision, Recall, F1)
        print("\nClassification Report (Custom CNN):")
        report_custom = classification_report(y_true, y_pred, target_names=clean_class_names)
        print(report_custom)
        
        # Matrice Grafica
        plot_confusion_matrix(y_true, y_pred, clean_class_names, 
                              "Custom CNN", "confusion_matrix_custom.png")
        
        # Salviamo il report su file per il LaTeX
        with open("report_custom.txt", "w") as f:
            f.write(report_custom)

    except FileNotFoundError:
        print("File ",{CUSTOM_CNN_WEIGHTS}," non trovato. Salto questo modello.")

    # --- ANALISI 2: TRANSFER LEARNING (RESNET18) ---
    print("\n--- VALUTAZIONE RESNET18 (TRANSFER) ---")
    try:
        resnet_model = load_transfer_model(TL_CNN_WEIGHTS, len(class_names))
        y_true_res, y_pred_res = get_predictions(resnet_model, val_loader)
        
        # Report Testuale
        print("\nClassification Report (ResNet18):")
        report_resnet = classification_report(y_true_res, y_pred_res, target_names=clean_class_names)
        print(report_resnet)
        
        # Matrice Grafica
        plot_confusion_matrix(y_true_res, y_pred_res, clean_class_names, 
                              "ResNet18 Transfer Learning", "confusion_matrix_resnet.png")
        
        with open("report_resnet.txt", "w") as f:
            f.write(report_resnet)
            
    except FileNotFoundError:
        print("File 'resnet18_tomato_transfer.pth' non trovato. Salto questo modello.")

if __name__ == "__main__":
    main()