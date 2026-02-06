import os
import kaggle
# Nota: se kaggle dà errore "not found", assicurarsi di aver fatto 'pip install kaggle'

print("--- DEBUG INIZIALE ---")
cwd = os.getcwd()
print(f"Lo script sta girando in questa cartella: {cwd}")

DATASET_NAME = "shylesh101/tomato-leaf-disease"
TARGET_DIR = "data"

FULL_PATH = os.path.join(cwd, TARGET_DIR)
print(f"Cercherò di salvare i dati qui: {FULL_PATH}")

def download_data():
    if not (os.path.exists(TARGET_DIR)):
        print(f"La cartella '{TARGET_DIR}' non esiste. La creo...")
        os.makedirs(TARGET_DIR)
        print("Directory ", TARGET_DIR, " ""creata")
    else:
        print(f"La cartella '{TARGET_DIR}' esiste già.")

    print("\n--- TENTATIVO DI DOWNLOAD ---")
    print(f"Provo a scaricare: {DATASET_NAME}")
    print("ATTENDERE... (Se il download parte, ci vorrà del tempo)")

    try:
        # Provo a forzare l'autenticazione per vedere se esplode qui
        kaggle.api.authenticate()
        print("Autenticazione Kaggle riuscita! (Il file kaggle.json è stato trovato)")

        # L'autenticazione avviene in automatico leggendo il file .kaggle/kaggle.json che contiente le API_KEY di kaggle
        kaggle.api.dataset_download_files(DATASET_NAME, TARGET_DIR, unzip=True)

    except Exception as e:
        print("\n!!! ERRORE !!!")
        print(f"Qualcosa è andato storto: {e}")
        print("Controlla che il file C:\\Users\\ASUS\\.kaggle\\kaggle.json sia corretto.")
        
if __name__ == "__main__":
    try:
        download_data()

        if (os.path.exists(TARGET_DIR)):
            print("\nContenuto della cartella scaricata:")
            print(os.listdir(TARGET_DIR))
        else:
            print("\nLa cartella dati è ancora vuota o inesistente.")

        # verifico cosa sto caricando e listo i file nella cartella assegnata per sicurezza
        print("Contenuto cartella assegnata:")
        print(os.listdir(TARGET_DIR))

    except Exception as e:
        print("C'è stato un errore:")
        print(e)
        print("Suggerimento: Hai controllato che il file kaggle.json sia valido e nella cartella .kaggle?")
