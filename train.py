import torch
import torch.nn as nn
import torch.optim as opt
from tqdm import tqdm # Crea una barra di caricamento nel terminale
from data_loader import get_data_loaders
from CNN_model_custom import CustomCNN

# --- 1. SETUP ---
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
BATCH_SIZE = 128


# Configurazione Device (Crea l'oggetto)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training su dispositivo: {device}")

def train_model():
    # Carico i dati
    train_loader, val_loader, test_loader, classes = get_data_loaders(BATCH_SIZE)

    # Istanza del Modello, num_classes vuole un INTERO (len(classes))
    model = CustomCNN(num_classes=len(classes))
    model = model.to(device)

    # Creo la funzione di calolo Loss
    criterion = nn.CrossEntropyLoss()
    
    # Creo l'ottimizzatore Adam
    optimizer = opt.Adam(model.parameters(), lr = LEARNING_RATE)

    # --- 2. TRAINING LOOP (Doppio Ciclo) ---
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

        # Mettiamo il modello in modalità "Allenamento" (abilita Dropout e Batch Norm)
        model.train()

        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        # CICLO INTERNO: Itera sui Batch
        # tqdm crea la barra di progresso
        for images, labels in tqdm(train_loader, desc = "Training"):

            # A. Sposta i dati su GPU
            images, labels = images.to(device), labels.to(device)

            # B. Zero Gradients
            # Azzero i gradienti dal passo precedente
            optimizer.zero_grad()

            # C. Forward Pass (Predizione)
            outputs = model(images) # Chiama il forward() automaticamente

            # D. Calcolo Loss (Errore)
            loss = criterion(outputs, labels)

            # E. Backward Pass (Backpropagation)
            # Calcola i gradienti (la direzione verso cui correggere)
            loss.backward()

            # Ottimizzazione
            optimizer.step()

            # Statistiche per monitorare
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1) # Prende la classe con probabilità più alta
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()

        # Calcolo metriche dell'epoca
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct_preds / total_preds
        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")

        # --- 3. VALIDATION
        # Qui controllo come va su dati mai visti, senza aggiornare i pesi
        validate(model, val_loader, criterion)

    print("\nTraining completato.")
    
    # Salva i pesi
    torch.save(model.state_dict(), "custom_cnn_tomato.pth")
    print("Modello salvato come 'custom_cnn_tomato.pth'")
    

def validate(model, loader, criterion):
    model.eval() # Modalità Valutazione (spegne Dropout e blocca BatchNorm)
    val_loss = 0.0
    correct = 0
    total = 0

    # torch.no_grad() -> "Non calcolare gradienti qui, risparmia memoria e tempo"
    with torch.no_grad():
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
    train_model()