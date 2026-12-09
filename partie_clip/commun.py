# Fonctions partagées par les scripts de la partie CLIP :
# chemins, liste des provinces, séparation entraînement / validation, poids des classes,
# tête MLP, métriques et sauvegarde des résultats.

import csv
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Chemins
ICI = os.path.dirname(os.path.abspath(__file__))
# Données : train.csv, test.csv, images_train/, images_test/ (voir LISEZMOI.md)
DONNEES = os.environ.get("DONNEES_PROJET", os.path.join(ICI, "..", "donnees"))
# Tout ce que les scripts produisent va ici
RESULTATS = os.environ.get("RESULTATS_PROJET", os.path.join(ICI, "..", "resultats"))
VECTEURS = os.path.join(RESULTATS, "vecteurs")

# Modèle CLIP pré-entraîné d'OpenAI (téléchargé depuis Hugging Face au premier lancement)
NOM_CLIP = "openai/clip-vit-large-patch14"

# Ordre fixe des classes : la sortie i du modèle correspond à PROVINCES[i]
PROVINCES = ["Ontario", "British Columbia", "Alberta", "Quebec", "Saskatchewan", "Manitoba"]
GRAINE = 42

# Validation : 10 % du train, par blocs géographiques de 50 km
BLOC_KM = 50
FRACTION_VAL = 0.10
VALIDATION = {"type": "blocs geographiques stratifies par province", "bloc_km": BLOC_KM,
              "fraction": FRACTION_VAL, "graine": GRAINE}


def charger_vecteurs(split):
    # Charge les vecteurs de l'étape 1 et transforme la province en entier 0 à 5
    d = dict(np.load(os.path.join(VECTEURS, f"{split}.npz")))
    d["y"] = np.array([PROVINCES.index(r) for r in d["region"]], dtype=np.int64)
    return d


def garder(d, masque):
    # Garde seulement les lignes choisies dans chaque colonne du dictionnaire
    return {k: v[masque] for k, v in d.items()}


def separer_validation(sequences, latitude, longitude, y, bloc_km=BLOC_KM, fraction=FRACTION_VAL):
    # Renvoie un masque : True = image de validation.
    # Pourquoi des blocs géographiques : les photos d'une même rue sont presque
    # identiques. Une séparation au hasard (ou par séquence) laisse des photos de
    # validation à quelques mètres d'une photo d'entraînement, et la validation devient
    # beaucoup plus facile que le test.
    # Latitude et longitude servent seulement à faire les groupes, jamais d'entrée au modèle.
    df = pd.DataFrame({"seq": sequences, "lat": latitude, "lon": longitude, "y": y})

    # Position de chaque séquence = sa position médiane (une séquence n'est jamais coupée)
    pos = df.groupby("seq")[["lat", "lon"]].median()

    # Conversion en km pour avoir des carrés de taille à peu près constante
    # (un degré de longitude rétrécit vers le nord, d'où le cosinus)
    y_km = pos["lat"] * 111.2
    x_km = pos["lon"] * 111.2 * np.cos(np.radians(pos["lat"]))
    bloc_de_seq = (np.floor(x_km / bloc_km).astype(int).astype(str) + "_" +
                   np.floor(y_km / bloc_km).astype(int).astype(str))
    df["bloc"] = df["seq"].map(bloc_de_seq)

    # Chaque bloc est rattaché à la province majoritaire de ses images
    images_par_bloc = df.groupby("bloc").size()
    province_du_bloc = df.groupby("bloc")["y"].agg(lambda s: s.value_counts().idxmax())

    # Pour chaque province, on tire des blocs au hasard jusqu'à ~10 % de ses images
    rng = np.random.default_rng(GRAINE)
    blocs_val = set()
    for c in range(len(PROVINCES)):
        blocs_c = province_du_bloc.index[province_du_bloc == c].to_numpy()
        cible, cumul = fraction * (df["y"] == c).sum(), 0
        for b in rng.permutation(blocs_c):
            if cumul >= cible:
                break
            # On saute un bloc trop gros (ex. Toronto) qui dépasserait trop la cible
            if cumul + images_par_bloc[b] > 1.3 * cible:
                continue
            blocs_val.add(b)
            cumul += images_par_bloc[b]

    seq_val = set(bloc_de_seq.index[bloc_de_seq.isin(blocs_val)])
    return np.array([s in seq_val for s in sequences])


def poids_classes(y):
    # Poids inverses du nombre d'images par province (l'Ontario fait 46 % du train).
    # Une erreur sur une province rare coûte donc plus cher dans la perte.
    compte = np.bincount(y, minlength=len(PROVINCES)).astype(np.float64)
    compte = np.maximum(compte, 1)
    w = len(y) / (len(PROVINCES) * compte)
    return torch.tensor(w, dtype=torch.float32)


class Normaliser(nn.Module):
    # Met chaque vecteur à la norme 1 : pour CLIP, seule la direction du vecteur compte
    def forward(self, x):
        return F.normalize(x, dim=1)


def construire_reseau(dim_entree, cachees, dropout=0.3):
    # cachees = []         : régression logistique, Linear(dim_entree, 6)
    # cachees = [512]      : MLP à une couche cachée
    # cachees = [512, 128] : MLP à deux couches cachées
    # Pas de softmax à la fin : CrossEntropyLoss s'en charge
    couches = [Normaliser()]
    d = dim_entree
    for h in cachees:
        couches += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    couches.append(nn.Linear(d, len(PROVINCES)))
    return nn.Sequential(*couches)


def metriques(y_vrai, y_pred):
    # Précision : % d'images bien classées
    # Précision balancée : moyenne des précisions des 6 provinces (notre critère principal)
    # Matrice de confusion : lignes = vraie province, colonnes = province prédite
    k = len(PROVINCES)
    mc = np.zeros((k, k), dtype=np.int64)
    np.add.at(mc, (y_vrai, y_pred), 1)
    par_classe = mc.diagonal() / np.maximum(mc.sum(axis=1), 1)
    presentes = mc.sum(axis=1) > 0
    return {
        "precision": float((y_vrai == y_pred).mean()),
        "precision_balancee": float(par_classe[presentes].mean()),
        "par_province": {p: float(v) for p, v in zip(PROVINCES, par_classe)},
        "confusion": mc,
    }


def ecrire_confusion(chemin, mc):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vraie \\ predite"] + PROVINCES)
        for p, ligne in zip(PROVINCES, mc):
            w.writerow([p] + ligne.tolist())


def afficher(nom_split, m):
    pp = "  ".join(f"{p[:7]} {v * 100:5.1f}" for p, v in m["par_province"].items())
    print(f"    {nom_split:<5} précision {m['precision'] * 100:5.1f} % | balancée "
          f"{m['precision_balancee'] * 100:5.1f} % | {pp}")


def finaliser(dossier, nom, config, m_val, m_test, extra=None):
    # Écrit les matrices de confusion et resume.json d'une expérience terminée
    ecrire_confusion(os.path.join(dossier, "confusion_val.csv"), m_val["confusion"])
    ecrire_confusion(os.path.join(dossier, "confusion_test.csv"), m_test["confusion"])
    config = {**config, "validation": VALIDATION}
    if not os.path.exists(os.path.join(dossier, "config.json")):
        with open(os.path.join(dossier, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    resume = {"nom": nom, "config": config, **(extra or {})}
    for s, m in (("val", m_val), ("test", m_test)):
        resume[s] = {k: v for k, v in m.items() if k != "confusion"}
    with open(os.path.join(dossier, "resume.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)
    afficher("val", m_val)
    afficher("TEST", m_test)
    return resume


def ajouter_resultats(chemin, resumes):
    # Ajoute une ligne par expérience dans resultats.csv (sans écraser les anciennes)
    deja = set()
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            deja = {ligne["nom"] for ligne in csv.DictReader(f)}
    colonnes = (["nom", "val_precision", "val_precision_balancee", "test_precision",
                 "test_precision_balancee"] + [f"test_{p}" for p in PROVINCES])
    nouveaux = [r for r in resumes if r["nom"] not in deja]
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not deja:
            w.writerow(colonnes)
        for r in nouveaux:
            w.writerow([r["nom"], f"{r['val']['precision']:.4f}", f"{r['val']['precision_balancee']:.4f}",
                        f"{r['test']['precision']:.4f}", f"{r['test']['precision_balancee']:.4f}"]
                       + [f"{r['test']['par_province'][p]:.4f}" for p in PROVINCES])
    print(f"\n{len(nouveaux)} ligne(s) ajoutée(s) à {chemin}")
