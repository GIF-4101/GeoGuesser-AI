
import torch
from torch.utils.data import DataLoader, Subset
from dataset import Dataset
from torchvision import transforms
from model import build_model
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

def plot_cm(ax, matrix, title, fmt, cmap="Blues", vmax=None):
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(regions, rotation=45, ha="right")
    ax.set_yticklabels(regions)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")

    # Écrire la valeur dans chaque case (texte blanc sur fond foncé)
    seuil = matrix.max() / 2
    for i in range(6):
        for j in range(6):
            ax.text(j, i, format(matrix[i, j], fmt),
                    ha="center", va="center",
                    color="white" if matrix[i, j] > seuil else "black",
                    fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

batch_size = 16


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# Charger les données de test
test_set = Dataset(
    "data/test.csv",
    "data/images_resized/test",
    transform=transform
)

# Pour commencer, tester seulement 100 images
small_test_set = Subset(
    test_set,
    range(min(10000, len(test_set))) #changer ici si on veut plus ou moins d'images
)

test_loader = DataLoader(
    small_test_set,
    batch_size=batch_size,
    shuffle=False
)

# Charger le modèle entraîné
model = build_model(6).to("cuda")
model.load_state_dict(
    torch.load("results/model.pt", map_location="cuda")
)

model.eval()

regions = ["Ontario", "BC", "Alberta", "Quebec", "Saskatchewan", "Manitoba"]

total_loss = 0.0
correct = 0
total = 0

# Listes pour la matrice de confusion
all_true = []
all_pred = []

# Évaluation sans modifier les poids du modèle
with torch.no_grad():
    for X, y in test_loader:
        X, y = X.to("cuda"), y.to("cuda")

        y_hat = model(X)

        predictions = torch.argmax(y_hat, dim=1)

        correct += (predictions == y).sum().item()
        total += y.size(0)
        all_true.extend(y.cpu().tolist())
        all_pred.extend(predictions.cpu().tolist())

accuracy = 100 * correct / total

print("Résultats sur les données de test")
print(f"Accuracy test: {accuracy:.2f}%")
print(f"Images testées: {total}")

# Matrice de confusion : lignes = vraie classe, colonnes = classe prédite
cm = confusion_matrix(all_true, all_pred, labels=range(6))

# Rappel par classe
recall = np.diag(cm) / cm.sum(axis=1).clip(min=1)

# Normalisation par ligne : chaque ligne somme à 100 % (diagonale = rappel)
cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100

fig, ax = plt.subplots(figsize=(8, 7))
plot_cm(ax, cm_pct, "Matrice de confusion (% par vraie classe)", ".1f", vmax=100)
plt.tight_layout()

# Sauvegarder AVANT plt.show()
plt.savefig("results/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()