import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        
        # --- BLOCCO 1: Estrazione Features di Basso Livello ---
        # Input: (3, 224, 224)
        # Conv2d: 3 canali in ingresso -> 32 filtri in uscita. Kernel 3x3. Padding 1 (mantiene dimensioni).
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) # Normalizza l'output per velocizzare il training
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) # Dimezza le dimensioni (224->112)

        # --- BLOCCO 2 ---
        # Input: (32, 112, 112) -> Output (64, 56, 56)
        # Raddoppio i filtri (32->64) perché le features diventano più complesse
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # --- BLOCCO 3 ---
        # Input: (64, 56, 56) -> Output (128, 28, 28)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # --- BLOCCO 4 (Opzionale ma utile per immagini grandi) ---
        # Input: (128, 28, 28) -> Output (256, 14, 14)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # --- CLASSIFICATORE (Testa della rete) ---
        # A questo punto ho un tensore di dimensione (256, 14, 14).
        # Devo appiattirlo in un vettore lungo: 256 * 14 * 14 = 50.176 neuroni!
        self.flatten_dim = 256 * 14 * 14
        
        self.fc1 = nn.Linear(self.flatten_dim, 512) # Primo layer denso
        self.dropout = nn.Dropout(0.5)              # Spegne il 50% dei neuroni per evitare overfitting
        self.fc2 = nn.Linear(512, num_classes)      # Output finale (10 classi)

    def forward(self, x):
        # Definiamo il flusso dei dati
        
        # Blocco 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)   # Attivazione non lineare
        x = self.pool(x)
        
        # Blocco 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Blocco 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Blocco 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Flattening e Classificazione
        x = x.view(-1, self.flatten_dim) # Appiattisce: (Batch, 50176)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)              # Dropout solo prima dell'ultimo layer
        x = self.fc2(x)                  # Niente Softmax qui! (Lo fa la Loss function CrossEntropy)
        
        return x

# Test rapido dimensioni
if __name__ == "__main__":
    model = CustomCNN(num_classes=10)
    # Creiamo un finto batch di immagini (batch_size=1, canali=3, H=224, W=224)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}") # Deve stampare [1, 10]
    print("Architettura Custom definita correttamente.")