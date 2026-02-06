import torch
import torch.nn as nn
import torch.optim as opt
from torchvision import models # Libreria che contiene i modelli famosi (ResNet, VGG, AlexNet...)
from tqdm import tqdm
from data_loader import get_data_loaders

# --- 1. SETUP COSTANTI ---
LEARNING_RATE = 0.001
NUM_EPOCHS = 10 
BATCH_SIZE = 64 # ResNet è più pesante della Custom, 64 è un buon compromesso per la VRAM

# Rilevamento Hardware: Se hai CUDA (NVIDIA) usa quello, altrimenti CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training Transfer Learning su dispositivo: {device}")

def build_resnet18_transfer(num_classes):
    """
    Questa funzione prende il cervello di ResNet18 (già istruito) 
    e lo adatta per riconoscere i nostri pomodori.
    """
    
    # STEP A: SCARICAMENTO DEL "CERVELLO"
    # Carichiamo ResNet18 con i pesi 'DEFAULT' (addestrati su ImageNet).
    # La rete scaricata sa già riconoscere linee, curve, occhi, peli, texture complesse.
    print("Scaricamento pesi pre-addestrati ResNet18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # STEP B: CONGELAMENTO (FREEZING)
    # Questa è la chiave del Transfer Learning.
    # Blocchiamo tutti i parametri (pesi) della rete affinché non vengano modificati.
    # Non vogliamo che la rete "dimentichi" come si vedono i bordi mentre impara i pomodori.
    for param in model.parameters():
        param.requires_grad = False # False = "Non calcolare gradienti, non aggiornare questo peso"

    # STEP C: CHIRURGIA (Sostituzione dell'ultimo layer)
    # ResNet18 originale finisce con un layer 'fc' (Fully Connected) che ha:
    # - Input: 512 features (estratte dai layer precedenti)
    # - Output: 1000 classi (cani, gatti, auto, ecc...)
    
    # 1. Leggiamo quante features entrano nell'ultimo layer (sono 512 per ResNet18)
    num_ftrs = model.fc.in_features
    
    # 2. Sostituiamo il layer 'fc' vecchio con uno NUOVO.
    # IMPORTANTE: I nuovi layer creati da zero hanno di default requires_grad=True (quindi si addestrano!)
    # Creiamo un collegamento da 512 (input) a 'num_classes' (10, i nostri pomodori).
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

def train_transfer_model():
    # 1. CARICAMENTO DATI
    # Usiamo il tuo data_loader collaudato
    train_loader, val_loader, test_loader, classes = get_data_loaders(batch_size_def=BATCH_SIZE)
    
    # 2. COSTRUZIONE MODELLO
    # Chiamiamo la funzione che fa la "chirurgia"
    model = build_resnet18_transfer(num_classes=len(classes))
    model = model.to(device) # Spostiamo il Frankenstein sulla GPU

    # 3. DEFINIZIONE REGOLE
    criterion = nn.CrossEntropyLoss()
    
    # 4. OTTIMIZZATORE (ATTENZIONE QUI!)
    # Passiamo ad Adam SOLO i parametri di 'model.fc' (la testa nuova).
    # Perché? Perché il resto della rete è congelato (requires_grad=False).
    # Sarebbe inutile dire ad Adam di guardare pesi che tanto non può cambiare.
    optimizer = opt.Adam(model.fc.parameters(), lr=LEARNING_RATE)

    # --- 5. TRAINING LOOP (Identico alla Custom CNN) ---
    print(f"\nInizio Training ResNet18 per {NUM_EPOCHS} epoche...")
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        # FASE TRAINING
        model.train() # Nota: Anche se congelata, model.train() serve per gestire Dropout/BatchNorm correttamente
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        for images, labels in tqdm(train_loader, desc="Training"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()       # Pulisci i gradienti vecchi
            outputs = model(images)     # Forward (La parte congelata estrae features, la testa classifica)
            loss = criterion(outputs, labels) # Calcola errore
            loss.backward()             # Backward (Calcola gradienti SOLO per la testa)
            optimizer.step()            # Aggiorna pesi SOLO della testa
            
            # Statistiche
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct_preds / total_preds
        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")
        
        # FASE VALIDATION (Esame)
        validate(model, val_loader, criterion)

    # 6. SALVATAGGIO
    print("\nTraining Transfer Learning completato.")
    torch.save(model.state_dict(), "resnet18_tomato_transfer.pth")
    print("Modello salvato come 'resnet18_tomato_transfer.pth'")

def validate(model, loader, criterion):
    """ Funzione di validazione standard (uguale a prima) """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad(): # Niente gradienti qui!
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = val_loss / len(loader.dataset)
    accuracy = correct / total
    print(f"Val Loss:   {avg_loss:.4f} | Val Acc:   {accuracy:.4f}")

if __name__ == "__main__":
    train_transfer_model()