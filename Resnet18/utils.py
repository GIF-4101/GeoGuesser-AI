import os
import pandas as pd
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from scipy.spatial import cKDTree
import torch


def preprocess_folder(csv_path, src_dir, dst_dir,
                      crop_size=(682, 512), final_size=(341, 256),   # PIL : (largeur, hauteur)
                      workers=8):
    """Pour chaque image du CSV, en parallèle :
    original (src_dir) -> crop central 682x512 (agrandie sans déformation si trop petite)
    -> réduction en 341x256 -> écrase l'image de dst_dir.
    Les originaux de src_dir ne sont jamais modifiés."""
    os.makedirs(dst_dir, exist_ok=True)
    width, height = crop_size
    ids = pd.read_csv(csv_path)["id"].tolist()

    def process(i):
        with Image.open(f"{src_dir}/{i}.jpg") as img:
            img = img.convert("RGB")

        w, h = img.size
        if w < width or h < height:                      # trop petite : agrandir sans déformer
            scale = max(width / w, height / h)
            img = img.resize((max(width, round(w * scale)),
                              max(height, round(h * scale))), Image.LANCZOS)
            w, h = img.size

        left, top = (w - width) // 2, (h - height) // 2
        out = img.crop((left, top, left + width, top + height)).resize(final_size, Image.LANCZOS)

        dst = f"{dst_dir}/{i}.jpg"
        tmp = dst + ".tmp"
        out.save(tmp, format="JPEG", quality=95)
        os.replace(tmp, dst)                             # remplacement atomique, pas de fichier corrompu

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(process, ids))                       # list() fait remonter les erreurs

    # Vérification : une seule taille attendue
    with ThreadPoolExecutor(max_workers=workers) as ex:
        print(dst_dir, Counter(ex.map(lambda i: Image.open(f"{dst_dir}/{i}.jpg").size, ids)))

def spatial_split(csv_path, val_fraction=0.1, cell_deg=0.5, buffer_km=10,
                  seed=0, lat_col="latitude", lon_col="longitude"):
    """Retourne (train_idx, val_idx) : indices de lignes du CSV."""
    df = pd.read_csv(csv_path)
    lat = df[lat_col].to_numpy(dtype=float)
    lon = df[lon_col].to_numpy(dtype=float)
    n = len(df)

    # 1) Regrouper les points par cases de cell_deg x cell_deg
    ci = np.floor(lat / cell_deg).astype(np.int64)
    cj = np.floor(lon / cell_deg).astype(np.int64)
    key = ci * 100_000 + cj
    cells, inv = np.unique(key, return_inverse=True)
    counts = np.bincount(inv)

    # 2) Tirer des cases au hasard jusqu'à ~val_fraction des images
    rng = np.random.default_rng(seed)
    target = int(val_fraction * n)
    chosen = np.zeros(len(cells), dtype=bool)
    total = 0
    for c in rng.permutation(len(cells)):
        if total >= target:
            break
        if total + counts[c] > target * 1.05:   # évite une case énorme (ex. grande ville)
            continue
        chosen[c] = True
        total += counts[c]
    is_val = chosen[inv]

    # 3) Zone tampon : retirer du train ce qui est trop proche de la validation
    R = 6371.0
    la, lo = np.radians(lat), np.radians(lon)
    xyz = R * np.stack([np.cos(la) * np.cos(lo),
                        np.cos(la) * np.sin(lo),
                        np.sin(la)], axis=1)
    dist_to_val, _ = cKDTree(xyz[is_val]).query(xyz, k=1)   # distance (km) à la val la plus proche
    is_train = (~is_val) & (dist_to_val > buffer_km)

    val_idx = rng.permutation(np.where(is_val)[0]).tolist()
    train_idx = rng.permutation(np.where(is_train)[0]).tolist()

    print(f"Val: {len(val_idx)} ({len(val_idx)/n:.1%}) | Train: {len(train_idx)} "
          f"| Retirées (tampon): {n - len(val_idx) - len(train_idx)}")
    print(f"Distance min train -> val: {dist_to_val[is_train].min():.1f} km")
    return train_idx, val_idx

def evaluate(model, loader, criterion, device):
    """Retourne (loss moyenne, accuracy en %) sur un DataLoader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            y_hat = model(X)
            loss = criterion(y_hat, y)
            total_loss += loss.item() * y.size(0)
            correct += (y_hat.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, 100 * correct / total


if __name__ == "__main__":
    for split in ["train", "test"]:
        preprocess_folder(f"data/{split}.csv", f"data/images/{split}",
                          f"data/images_resized/{split}")