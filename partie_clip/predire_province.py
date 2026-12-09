# Utiliser le modèle final (CLIP avec 3 blocs affinés + tête MLP) pour prédire la
# province de nouvelles photos.
#
# Usage :
#   python predire_province.py --images ../donnees/images_test
#   python predire_province.py --images ../donnees/images_test --csv ../donnees/test.csv
#
# --csv est optionnel : on ne prédit que les id du fichier, et s'il a une colonne
# `region`, on affiche aussi les métriques.
# Sortie : un CSV avec id, province prédite et la probabilité de chaque province.

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from transformers import CLIPImageProcessor

import commun as C
from etape3_affiner_clip import ClipAffine


class Images(Dataset):
    # Prétraitement standard de CLIP, comme pour la validation et le test
    def __init__(self, ids, dossier, processeur):
        self.ids, self.dossier, self.processeur = ids, dossier, processeur

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.dossier, f"{self.ids[i]}.jpg")) as im:
            return self.processeur(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


def charger_modele(chemin, n_blocs):
    model = ClipAffine(n_blocs, C.construire_reseau(768, [512, 128]))
    poids = torch.load(chemin, map_location="cpu", weights_only=False)
    # meilleur.pt de l'étape 3 contient aussi l'optimiseur : on prend seulement le modèle
    if "modele" in poids:
        poids = poids["modele"]
    # Le fichier ne contient que les parties entraînées, le reste vient de CLIP
    _, inattendues = model.load_state_dict(poids, strict=False)
    assert not inattendues, f"clés inconnues dans le fichier de poids : {inattendues[:5]}"
    return model.to("cuda").eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="dossier des <id>.jpg")
    p.add_argument("--csv", help="optionnel : CSV avec une colonne id (et region)")
    p.add_argument("--poids", default=os.path.join(C.RESULTATS, "affine_clip_N3", "meilleur.pt"))
    p.add_argument("--n_blocs", type=int, default=3)
    p.add_argument("--sortie", default=os.path.join(C.RESULTATS, "predictions_province.csv"))
    p.add_argument("--lot", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("Pas de GPU : arrêt")
        return
    if os.path.exists(args.sortie):
        raise SystemExit(f"{args.sortie} existe déjà : choisir un autre nom avec --sortie")

    if args.csv:
        table = pd.read_csv(args.csv, dtype={"id": str})
        ids = table["id"].tolist()
    else:
        table = None
        ids = sorted(f[:-4] for f in os.listdir(args.images) if f.lower().endswith(".jpg"))
    print(f"{len(ids)} images")

    model = charger_modele(args.poids, args.n_blocs)
    processeur = CLIPImageProcessor.from_pretrained(C.NOM_CLIP)
    chargeur = DataLoader(Images(ids, args.images, processeur), batch_size=args.lot,
                          num_workers=args.workers, pin_memory=True)

    # Softmax des 6 scores = probabilités ; la plus grande = la prédiction
    probas = []
    for x in chargeur:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x.to("cuda", non_blocking=True).half())
        probas.append(torch.softmax(logits.float(), dim=1).cpu())
    probas = torch.cat(probas).numpy()
    pred = probas.argmax(1)

    sortie = pd.DataFrame({"id": ids, "province_predite": [C.PROVINCES[k] for k in pred]})
    for k, nom in enumerate(C.PROVINCES):
        sortie[f"proba_{nom}"] = probas[:, k].round(4)
    os.makedirs(os.path.dirname(os.path.abspath(args.sortie)), exist_ok=True)
    sortie.to_csv(args.sortie, index=False)
    print(f"écrit : {args.sortie}")

    # Métriques si les vraies provinces sont connues
    if table is not None and "region" in table.columns:
        connues = table["region"].isin(C.PROVINCES).to_numpy()
        vrai = np.array([C.PROVINCES.index(r) for r in table["region"][connues]])
        m = C.metriques(vrai, pred[connues])
        C.afficher("", m)
        print("Matrice de confusion (lignes = vraie, colonnes = prédite) :")
        print(pd.DataFrame(m["confusion"], index=C.PROVINCES, columns=[q[:7] for q in C.PROVINCES]).to_string())


if __name__ == "__main__":  # obligatoire sous Windows (workers du DataLoader)
    main()
