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
    print("Caricamento dati...")
    # Usiamo batch_size=1 per scorrere le immagini una ad una
    _, _, test_loader, classes = get_data_loaders(batch_size_def=1)
    
    # --- MODIFICA: CERCHIAMO UNA CLASSE SPECIFICA ---
    target_class_name = "Tomato___Spider_mites Two-spotted_spider_mite" # La classe simile a quella difficile
    print(f"Sto cercando un'immagine di: {target_class_name}...")
    
    found_image = None
    found_label = None
    
    # Scorriamo il test loader finché non troviamo la classe giusta
    for images, labels in test_loader:
        current_idx = labels[0].item()
        current_class = classes[current_idx]
        
        if current_class == target_class_name:
            found_image = images[0] # Tensore [3, 224, 224]
            found_label = current_idx
            print("Trovata!")
            break
    
    if found_image is None:
        print(f"Non ho trovato nessuna immagine per {target_class_name} nel Test Set.")
        return

    original_image = found_image
    class_name = classes[found_label].replace("Tomato___", "")
    print(f"Immagine selezionata: {class_name}")

    # 2. Carichiamo il Modello
    print("Caricamento modello...")
    model = CustomCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # 3. GLI HOOKS (Uguale a prima)
    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output)
    
    target_layer = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
            break
    
    if target_layer is None: return
    handle = target_layer.register_forward_hook(hook_fn)

    # 4. Forward Pass
    # Dobbiamo rimettere la dimensione batch [1, 3, 224, 224]
    input_tensor = original_image.unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        model(input_tensor)
    handle.remove()

    # 5. Visualizzazione (Uguale a prima)
    activation = feature_maps[0][0]
    num_filters = activation.shape[0]
    
    print(f"Visualizzazione di {num_filters} feature maps...")
    fig = plt.figure(figsize=(20, 8))
    gs = gridspec.GridSpec(4, 11, figure=fig)
    
    ax_orig = fig.add_subplot(gs[:, 0:3])
    ax_orig.imshow(normalize_image_for_plot(original_image))
    ax_orig.set_title(f"CASO AMBIGUO\nClasse: {class_name}", fontsize=14, fontweight='bold', color='red')
    ax_orig.axis('off')
    
    for i in range(num_filters):
        row = i // 8
        col = i % 8
        ax = fig.add_subplot(gs[row, col + 3]) 
        filter_img = activation[i].cpu().numpy()
        ax.imshow(filter_img, cmap='viridis')
        ax.axis('off')

    plt.suptitle(f"Analisi Feature Maps su Classe Critica: {class_name}", fontsize=18)
    plt.tight_layout()
    plt.savefig("feature_maps_spider_mites.png")
    print("Immagine salvata come 'feature_maps_spider_mites.png'")
    plt.show()

if __name__ == "__main__":
    visualize_feature_maps()