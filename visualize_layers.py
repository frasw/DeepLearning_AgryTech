import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from PIL import Image
import os
import matplotlib.gridspec as gridspec

# Importiamo la tua architettura
from CNN_model_custom import CustomCNN
from data_loader import get_data_loaders

# Nomi file con pesi salvati
CUSTOM_CNN_WEIGHTS = "custom_cnn_tomato_32_Best.pth"

# --- CONFIGURAZIONE ---
MODEL_PATH = CUSTOM_CNN_WEIGHTS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_image_for_plot(img_tensor):
    """
    Converte un tensore normalizzato (per la rete) in un'immagine visibile (per noi).
    Inverte la normalizzazione ImageNet.
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = img_tensor.cpu().numpy().transpose((1, 2, 0)) # Da (C,H,W) a (H,W,C)
    img = std * img + mean # Un-normalize
    img = np.clip(img, 0, 1) # Assicura che i valori siano tra 0 e 1
    return img

def visualize_feature_maps():
    # 1. Carichiamo un'immagine dal Test Set usando il tuo loader
    print("Caricamento dati...")
    # Nota: Ho corretto 'batch_size_def' in 'batch_size' per compatibilità col data_loader
    _, _, test_loader, classes = get_data_loaders(batch_size_def=1)
    
    # Prendiamo la PRIMA immagine del test set
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    original_image = images[0]
    label_idx = labels[0].item()
    class_name = classes[label_idx].replace("Tomato___", "")
    
    print(f"Immagine selezionata: {class_name}")

    # 2. Carichiamo il Modello
    print("Caricamento modello...")
    model = CustomCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # 3. GLI HOOKS (Gli "Uncini")
    # Qui avviene la magia: inseriamo una "spia" nel primo layer convoluzionale
    # per intercettare l'output (le feature maps) mentre l'immagine passa.
    feature_maps = []
    
    def hook_fn(module, input, output):
        feature_maps.append(output) # Salviamo l'output del layer
    
    # Attacchiamo l'hook al PRIMO layer convoluzionale del PRIMO blocco
    # --- RICERCA AUTOMATICA PRIMO LAYER---
    # Cerchiamo il primo modulo 'Conv2d' disponibile nella rete, a prescindere dal nome
    target_layer = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
            print(f"Trovato layer convoluzionale: {name}")
            break
    
    if target_layer is None:
        print("Errore: Non ho trovato nessun layer Conv2d nel modello!")
        return

    # Attacchiamo l'hook al layer trovato
    handle = target_layer.register_forward_hook(hook_fn)
    # ---------------------------------------------

    # 4. Forward Pass
    images = images.to(DEVICE)
    with torch.no_grad():
        model(images)
    
    # Rimuoviamo l'hook per pulizia
    handle.remove()

    # 5. Visualizzazione (AGGIORNATA CON LAYOUT CORRETTO)
    # Le feature maps sono un tensore [1, 32, 224, 224] (32 filtri)
    activation = feature_maps[0][0] # Prendiamo il primo (e unico) elemento del batch
    num_filters = activation.shape[0] # 32
    
    print(f"Visualizzazione di {num_filters} feature maps...")

    # Creiamo una figura larga per ospitare tutto comodamente
    fig = plt.figure(figsize=(20, 8))
    
    # --- CORREZIONE QUI ---
    # Usiamo GridSpec per dividere lo spazio: 
    # 4 righe, 11 colonne totali (3 per immagine + 8 per filtri).
    gs = gridspec.GridSpec(4, 11, figure=fig) # <--- CAMBIATO DA 10 A 11
    
    # A. Immagine Originale (Occupa le prime 3 colonne a sinistra)
    ax_orig = fig.add_subplot(gs[:, 0:3]) # Tutte le righe, colonne da 0 a 3
    ax_orig.imshow(normalize_image_for_plot(original_image))
    ax_orig.set_title(f"INPUT REALE\nClasse: {class_name}", fontsize=14, fontweight='bold')
    ax_orig.axis('off')
    
    # B. I 32 Filtri (Occupano le restanti 8 colonne a destra)
    for i in range(num_filters):
        # Calcoliamo riga e colonna locali per la griglia dei filtri
        row = i // 8
        col = i % 8
        
        # Posizioniamo nel GridSpec (offset colonna +3 per non coprire l'originale)
        # Ora col va da 0 a 7. col+3 va da 3 a 10. Max index 10 è valido su size 11.
        ax = fig.add_subplot(gs[row, col + 3]) 
        
        filter_img = activation[i].cpu().numpy()
        ax.imshow(filter_img, cmap='viridis') # Usa 'viridis' per vedere bene le attivazioni
        ax.axis('off')

    plt.suptitle(f"Analisi dei Filtri - Layer 1 (Feature Extraction) - {class_name}", fontsize=18)
    plt.tight_layout()
    plt.savefig("feature_maps_final.png")
    print("Immagine salvata come 'feature_maps_final.png'")
    plt.show()

if __name__ == "__main__":
    visualize_feature_maps()