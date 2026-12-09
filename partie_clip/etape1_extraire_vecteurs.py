# Étape 1 : passer toutes les images (train et test) une seule fois dans CLIP gelé
# et sauvegarder deux vecteurs par image :
#   clip    (768) : sortie de CLIP ViT-L/14
#   geoclip (512) : sortie du MLP de GeoCLIP appliqué au vecteur CLIP
# Les classifieurs de l'étape 2 travaillent ensuite sur ces vecteurs, sans rouvrir
# les images : quelques secondes par modèle au lieu d'une demi-heure.
#
# Usage :
#   python etape1_extraire_vecteurs.py               # toutes les images (~30 min sur GPU)
#   python etape1_extraire_vecteurs.py --limite 100  # essai rapide sur 100 images
#
# Sorties dans resultats/vecteurs/ :
#   morceaux/   fichiers de 2048 images (permettent de reprendre après un plantage)
#   train.npz, test.npz : id, clip, geoclip, region, sequence, latitude, longitude
# region = la cible. sequence, latitude et longitude servent seulement à séparer la
# validation et à la référence GeoCLIP : jamais d'entrée au modèle.

import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
import torch
from geoclip import GeoCLIP
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPImageProcessor

import commun as C

SPLITS = {
    "train": (os.path.join(C.DONNEES, "train.csv"), os.path.join(C.DONNEES, "images_train")),
    "test": (os.path.join(C.DONNEES, "test.csv"), os.path.join(C.DONNEES, "images_test")),
}
COLONNES = ["id", "region", "sequence", "latitude", "longitude"]


class Images(Dataset):
    # Ouvre une image et applique le prétraitement de CLIP (carré central 224 x 224)
    def __init__(self, ids, dossier, processeur):
        self.ids, self.dossier, self.processeur = ids, dossier, processeur

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        try:
            with Image.open(os.path.join(self.dossier, f"{id_}.jpg")) as im:
                x = self.processeur(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]
            return x, id_, None
        except Exception as e:
            # Image manquante ou abîmée : on la note et on continue
            return None, id_, str(e)


def assembler(lot):
    # Regroupe les images lisibles en un seul tenseur, garde la liste de tous les id
    xs = [x for x, _, err in lot if err is None]
    tous_ids = [id_ for _, id_, _ in lot]
    erreurs = {id_: err for _, id_, err in lot if err is not None}
    return (torch.stack(xs) if xs else None), tous_ids, erreurs


def vecteur_clip(sortie):
    # Selon la version de transformers, get_image_features renvoie un tenseur ou un objet
    return sortie if isinstance(sortie, torch.Tensor) else sortie.pooler_output


def nom_morceau(dossier, split, k):
    return os.path.join(dossier, "morceaux", f"{split}_{k:05d}.npz")


def extraire_split(split, ids, dossier_images, model, processeur, args, dossier_sortie):
    # Morceau k = images ids[k*taille : (k+1)*taille], dans l'ordre du CSV.
    # Les morceaux déjà écrits sont sautés : relancer la commande reprend où on était.
    taille = args.morceau
    n_morceaux = (len(ids) + taille - 1) // taille
    a_faire = [k for k in range(n_morceaux) if not os.path.exists(nom_morceau(dossier_sortie, split, k))]
    if not a_faire:
        print(f"[{split}] tous les morceaux existent déjà")
        return {}
    print(f"[{split}] {len(a_faire)}/{n_morceaux} morceaux à calculer")

    ids_a_faire = [i for k in a_faire for i in ids[k * taille:(k + 1) * taille]]
    chargeur = DataLoader(Images(ids_a_faire, dossier_images, processeur),
                          batch_size=args.batch,
                          shuffle=False,  # l'ordre doit rester celui des morceaux
                          num_workers=args.workers,
                          collate_fn=assembler,
                          pin_memory=True,
                          persistent_workers=args.workers > 0)

    tampon = []  # résultats en attente d'un morceau complet
    toutes_erreurs = {}
    i_morceau, vus, t0 = 0, 0, time.time()

    for n_lot, (x, tous_ids, erreurs) in enumerate(chargeur, 1):
        toutes_erreurs.update(erreurs)
        if x is not None:
            # Demi-précision et pas de gradient : moins de mémoire et plus rapide
            x = x.to("cuda", non_blocking=True).half()
            with torch.no_grad():
                v_clip = vecteur_clip(model.image_encoder.CLIP.get_image_features(pixel_values=x))
                v_geo = model.image_encoder.mlp(v_clip)  # MLP de GeoCLIP : 768 -> 512
            v_clip = v_clip.float().cpu().numpy()
            v_geo = v_geo.float().cpu().numpy()
        j = 0
        for id_ in tous_ids:
            if id_ in erreurs:
                tampon.append((id_, None, None))
            else:
                tampon.append((id_, v_clip[j], v_geo[j]))
                j += 1
        vus += len(tous_ids)

        # Dès qu'un morceau est complet, on l'écrit sur le disque
        while i_morceau < len(a_faire):
            k = a_faire[i_morceau]
            n_attendu = len(ids[k * taille:(k + 1) * taille])
            if len(tampon) < n_attendu:
                break
            bloc, tampon = tampon[:n_attendu], tampon[n_attendu:]
            bons = [b for b in bloc if b[1] is not None]
            chemin = nom_morceau(dossier_sortie, split, k)
            # Écriture dans un fichier temporaire puis renommage :
            # un morceau à moitié écrit n'est jamais pris pour un morceau terminé
            tmp = chemin + ".tmp.npz"
            np.savez(tmp,
                     id=np.array([b[0] for b in bons]),
                     clip=np.stack([b[1] for b in bons]).astype(np.float16),
                     geoclip=np.stack([b[2] for b in bons]).astype(np.float16))
            os.replace(tmp, chemin)
            i_morceau += 1

        if n_lot == 1 or n_lot % 20 == 0 or vus == len(ids_a_faire):
            vitesse = vus / max(time.time() - t0, 1e-6)
            reste = (len(ids_a_faire) - vus) / max(vitesse, 1e-6)
            print(f"  [{split}] {vus}/{len(ids_a_faire)} images | {vitesse:.1f} img/s | "
                  f"reste ~{reste / 60:.1f} min", flush=True)

    print(f"[{split}] terminé en {(time.time() - t0) / 60:.1f} min")
    return toutes_erreurs


def assembler_final(split, df, dossier_sortie, taille):
    # Colle tous les morceaux d'un split en un seul fichier, avec les étiquettes
    final = os.path.join(dossier_sortie, f"{split}.npz")
    if os.path.exists(final):
        print(f"[{split}] {final} existe déjà : pas écrasé")
        return
    n_morceaux = (len(df) + taille - 1) // taille
    morceaux = [np.load(nom_morceau(dossier_sortie, split, k)) for k in range(n_morceaux)]
    ids = np.concatenate([m["id"] for m in morceaux])
    clip = np.concatenate([m["clip"] for m in morceaux])
    geo = np.concatenate([m["geoclip"] for m in morceaux])
    etiq = df.set_index("id").loc[ids]  # étiquettes dans le même ordre que les vecteurs
    np.savez(final, id=ids, clip=clip, geoclip=geo,
             region=etiq["region"].to_numpy().astype(str),
             sequence=etiq["sequence"].to_numpy().astype(str),
             latitude=etiq["latitude"].to_numpy(np.float64),
             longitude=etiq["longitude"].to_numpy(np.float64))
    print(f"[{split}] {final} : clip {clip.shape}, geoclip {geo.shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=64)
    # 2 workers suffisent ; avec plus, Windows peut manquer de mémoire (WinError 1455)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--morceau", type=int, default=2048)
    p.add_argument("--limite", type=int, default=None, help="essai : seulement N images par split")
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("Aucun GPU détecté : arrêt (beaucoup trop long sur CPU)")
        return

    # Avec --limite, on écrit à part pour ne pas mélanger avec la vraie extraction
    dossier_sortie = os.path.join(C.RESULTATS, "vecteurs_essai") if args.limite else C.VECTEURS
    os.makedirs(os.path.join(dossier_sortie, "morceaux"), exist_ok=True)

    # Modèle GeoCLIP : on ne garde que l'encodeur d'images, gelé, en demi-précision
    model = GeoCLIP()
    # On jette la partie texte de CLIP et l'encodeur GPS (inutiles ici, et la mémoire
    # est limitée sous Windows)
    model.image_encoder.CLIP.text_model = None
    model.location_encoder = None
    gc.collect()
    model.image_encoder = model.image_encoder.half().to("cuda").eval()
    for param in model.image_encoder.parameters():
        param.requires_grad = False
    processeur = CLIPImageProcessor.from_pretrained(C.NOM_CLIP)

    erreurs, tables = {}, {}
    for split, (csv, dossier_images) in SPLITS.items():
        # id lu comme texte : sinon les longs id perdent des chiffres
        df = pd.read_csv(csv, usecols=COLONNES, dtype={"id": str, "sequence": str})
        if args.limite:
            df = df.iloc[:args.limite]
        tables[split] = df
        erreurs.update(extraire_split(split, df["id"].tolist(), dossier_images, model,
                                      processeur, args, dossier_sortie))

    if erreurs:
        with open(os.path.join(dossier_sortie, "images_illisibles.txt"), "a", encoding="utf-8") as f:
            for id_, err in erreurs.items():
                f.write(f"{id_}\t{err}\n")
        print(f"{len(erreurs)} images illisibles (voir images_illisibles.txt)")

    for split, df in tables.items():
        assembler_final(split, df, dossier_sortie, args.morceau)
    print("FIN")


if __name__ == "__main__":  
    main()
