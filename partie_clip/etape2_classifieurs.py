# Étape 2 : entraîner et comparer plusieurs classifieurs sur les vecteurs de l'étape 1.
# Aucune image n'est rouverte, donc tout est rapide (quelques minutes en tout).
#
# Expériences :
#   ref_geoclip_galerie_canada : GeoCLIP sans entraînement, galerie GPS = points du train
#   logreg_clip768  : régression logistique, Linear(768, 6)
#   mlp2_clip768    : MLP 768 -> 512 -> 128 -> 6  (sert de départ à l'étape 3)
#   mlp1_clip768    : MLP 768 -> 512 -> 6
#   mlp2_geoclip512 : MLP 512 -> 512 -> 128 -> 6 sur le vecteur GeoCLIP
#   mlp1_geoclip512 : MLP 512 -> 512 -> 6
#   knn_clip768     : k plus proches voisins, similarité cosinus
#
# Règles :
#   - l'époque (MLP) et k (kNN) sont choisis avec la précision balancée en validation
#   - le test est évalué une seule fois par expérience, à la fin
#   - une expérience déjà faite (resume.json existe) est sautée : pas de 2e test
#
# Usage :
#   python etape2_classifieurs.py
#   python etape2_classifieurs.py --rapide                   # essai : 1500 images, 1 époque
#   python etape2_classifieurs.py --seulement knn_clip768
#
# Sorties : resultats/<nom>/ (config.json, metrics.csv, meilleur.pt, matrices de
# confusion, resume.json) et une ligne par expérience dans resultats/resultats.csv

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import commun as C


def charger_donnees(rapide):
    tr, te = C.charger_vecteurs("train"), C.charger_vecteurs("test")
    if rapide:
        # Petit sous-ensemble fixe pour vérifier que tout roule
        rng = np.random.default_rng(C.GRAINE)
        tr = C.garder(tr, np.sort(rng.choice(len(tr["y"]), 1500, replace=False)))
        te = C.garder(te, np.sort(rng.choice(len(te["y"]), 300, replace=False)))
    return tr, te


# Référence : GeoCLIP + galerie canadienne

def haversine_km(lat1, lon1, lat2, lon2):
    # Distance à vol d'oiseau entre deux points, en km
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def experience_reference(nom, dossier, tr, val, te, device):
    # Pas d'entraînement : on prend GeoCLIP tel quel.
    # GeoCLIP compare le vecteur de l'image (512) au vecteur de chaque point GPS de la
    # galerie et choisit le plus semblable. La galerie = les points du train, donc le
    # point choisi a une province connue : c'est la prédiction.
    from geoclip import GeoCLIP

    model = GeoCLIP()
    loc_enc = model.location_encoder.to(device).eval()  # encodeur des positions GPS
    del model

    def encoder_galerie(lat, lon):
        gps = torch.tensor(np.stack([lat, lon], axis=1), dtype=torch.float32, device=device)
        with torch.no_grad():
            morceaux = [F.normalize(loc_enc(gps[i:i + 8192]).float(), dim=1) for i in range(0, len(gps), 8192)]
        return torch.cat(morceaux)

    def predire(requetes, galerie_vec, galerie):
        # Pour chaque image : point de la galerie le plus semblable (produit scalaire)
        q = F.normalize(torch.tensor(requetes["geoclip"], dtype=torch.float32, device=device), dim=1)
        idx = torch.cat([(q[i:i + 1024] @ galerie_vec.T).argmax(dim=1) for i in range(0, len(q), 1024)])
        idx = idx.cpu().numpy()
        dist = haversine_km(requetes["latitude"], requetes["longitude"],
                            galerie["latitude"][idx], galerie["longitude"][idx])
        return galerie["y"][idx], dist

    # Validation : galerie = partie entraînement seulement
    y_val, d_val = predire(val, encoder_galerie(tr["latitude"], tr["longitude"]), tr)
    # Test : galerie = tout le train (entraînement + validation)
    complet = {k: np.concatenate([tr[k], val[k]]) for k in ("latitude", "longitude", "y")}
    y_te, d_te = predire(te, encoder_galerie(complet["latitude"], complet["longitude"]), complet)

    extra = {"distance_km_test": {"mediane": float(np.median(d_te)),
                                  "pct_moins_25km": float((d_te < 25).mean()),
                                  "pct_moins_200km": float((d_te < 200).mean())},
             "distance_km_val_mediane": float(np.median(d_val))}
    print(f"    erreur médiane test : {extra['distance_km_test']['mediane']:.0f} km")
    return C.finaliser(dossier, nom, {"type": "reference", "galerie": "train.csv"},
                       C.metriques(val["y"], y_val), C.metriques(te["y"], y_te), extra)


# Régression logistique et MLP

@torch.no_grad()
def evaluer_reseau(model, X, y, critere, taille_lot=4096):
    model.eval()  # désactive le Dropout
    logits = torch.cat([model(X[i:i + taille_lot]) for i in range(0, len(X), taille_lot)])
    return critere(logits, y).item(), logits.argmax(dim=1).cpu().numpy()


def experience_reseau(nom, dossier, cle, cachees, tr, val, te, device, args):
    torch.manual_seed(C.GRAINE)
    # Vecteurs stockés en float16, réseaux entraînés en float32 (ils sont petits)
    Xtr = torch.tensor(tr[cle], dtype=torch.float32, device=device)
    ytr = torch.tensor(tr["y"], device=device)
    Xval = torch.tensor(val[cle], dtype=torch.float32, device=device)
    yval = torch.tensor(val["y"], device=device)
    Xte = torch.tensor(te[cle], dtype=torch.float32, device=device)

    model = C.construire_reseau(Xtr.shape[1], cachees).to(device)
    # Perte pondérée par province
    critere = nn.CrossEntropyLoss(weight=C.poids_classes(tr["y"]).to(device))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {"type": "reseau", "entree": cle, "dim_entree": Xtr.shape[1], "cachees": cachees,
              "dropout": 0.3 if cachees else 0.0, "lr": args.lr, "weight_decay": args.weight_decay,
              "taille_lot": args.lot, "epoques": args.epoques, "graine": C.GRAINE,
              "critere_choix": "precision_balancee en validation", "validation": C.VALIDATION}
    with open(os.path.join(dossier, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    meilleure, meilleure_epoque = -1.0, 0
    with open(os.path.join(dossier, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoque", "perte_train", "perte_val", "precision_val", "precision_balancee_val"])
        for ep in range(1, args.epoques + 1):
            # Une époque : on parcourt le train dans un ordre aléatoire, par lots
            model.train()
            ordre = torch.randperm(len(Xtr), device=device)
            somme, n = 0.0, 0
            for i in range(0, len(Xtr), args.lot):
                idx = ordre[i:i + args.lot]
                perte = critere(model(Xtr[idx]), ytr[idx])
                optim.zero_grad()
                perte.backward()
                optim.step()
                somme += perte.item() * len(idx)
                n += len(idx)

            # Validation : sert à garder la meilleure époque
            perte_val, pred_val = evaluer_reseau(model, Xval, yval, critere)
            m = C.metriques(val["y"], pred_val)
            w.writerow([ep, f"{somme / n:.5f}", f"{perte_val:.5f}",
                        f"{m['precision']:.5f}", f"{m['precision_balancee']:.5f}"])
            if m["precision_balancee"] > meilleure:
                meilleure, meilleure_epoque = m["precision_balancee"], ep
                torch.save({"etat": model.state_dict(), "config": config, "epoque": ep,
                            "provinces": C.PROVINCES}, os.path.join(dossier, "meilleur.pt"))
            if ep == 1 or ep % 5 == 0 or ep == args.epoques:
                print(f"    époque {ep:>2} | perte train {somme / n:.4f} | perte val {perte_val:.4f} | "
                      f"val balancée {m['precision_balancee'] * 100:5.1f} %")

    # On recharge la meilleure époque, puis on évalue le test une seule fois
    model.load_state_dict(torch.load(os.path.join(dossier, "meilleur.pt"), weights_only=False)["etat"])
    _, pred_val = evaluer_reseau(model, Xval, yval, critere)
    _, pred_te = evaluer_reseau(model, Xte, torch.tensor(te["y"], device=device), critere)
    print(f"    meilleure époque : {meilleure_epoque}")
    return C.finaliser(dossier, nom, config, C.metriques(val["y"], pred_val),
                       C.metriques(te["y"], pred_te), {"meilleure_epoque": meilleure_epoque})


# kNN sur les vecteurs CLIP 768

def knn_scores(Xq, Xref, yref, k_max, device, lot=1024):
    # Pour chaque image : province et similarité de ses k_max plus proches voisins.
    # Vecteurs normalisés, donc produit scalaire = similarité cosinus.
    q = F.normalize(torch.tensor(Xq, dtype=torch.float32, device=device), dim=1)
    r = F.normalize(torch.tensor(Xref, dtype=torch.float32, device=device), dim=1)
    yr = torch.tensor(yref, device=device)
    classes, sims = [], []
    for i in range(0, len(q), lot):
        s, idx = (q[i:i + lot] @ r.T).topk(k_max, dim=1)
        classes.append(yr[idx])
        sims.append(s)
    return torch.cat(classes), torch.cat(sims)


def knn_voter(classes, sims, k, poids):
    # Chaque voisin vote pour sa province, avec le poids de cette province.
    # Le petit terme en similarité sert seulement à départager les égalités.
    c, s = classes[:, :k], sims[:, :k]
    votes = torch.zeros(len(c), len(C.PROVINCES), device=c.device)
    votes.scatter_add_(1, c, poids[c] + 1e-4 * s)
    return votes.argmax(dim=1).cpu().numpy()


def experience_knn(nom, dossier, tr, val, te, device, valeurs_k):
    # On essaie plusieurs k, avec et sans votes pondérés, et on garde le meilleur en validation
    k_max = min(max(valeurs_k), len(tr["y"]))
    valeurs_k = [k for k in valeurs_k if k <= k_max]
    poids_tr = C.poids_classes(tr["y"]).to(device)
    un = torch.ones(len(C.PROVINCES), device=device)
    cl_val, s_val = knn_scores(val["clip"], tr["clip"], tr["y"], k_max, device)

    lignes, meilleur = [], None
    for pondere in (False, True):
        for k in valeurs_k:
            m = C.metriques(val["y"], knn_voter(cl_val, s_val, k, poids_tr if pondere else un))
            lignes.append([k, pondere, f"{m['precision']:.5f}", f"{m['precision_balancee']:.5f}"])
            print(f"    k={k:>3} pondéré={'oui' if pondere else 'non'} | val balancée "
                  f"{m['precision_balancee'] * 100:5.1f} %")
            if meilleur is None or m["precision_balancee"] > meilleur[0]:
                meilleur = (m["precision_balancee"], k, pondere, m)
    with open(os.path.join(dossier, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "vote_pondere", "precision_val", "precision_balancee_val"])
        w.writerows(lignes)

    _, k, pondere, m_val = meilleur
    config = {"type": "knn", "entree": "clip", "similarite": "cosinus", "k": k, "vote_pondere": pondere,
              "k_testes": valeurs_k, "critere_choix": "precision_balancee en validation",
              "validation": C.VALIDATION}
    with open(os.path.join(dossier, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"    choisi : k={k}, pondéré={'oui' if pondere else 'non'}")

    # Test : voisins cherchés dans tout le train (entraînement + validation), avec le k choisi
    ref_X = np.concatenate([tr["clip"], val["clip"]])
    ref_y = np.concatenate([tr["y"], val["y"]])
    cl_te, s_te = knn_scores(te["clip"], ref_X, ref_y, k, device)
    poids_complet = C.poids_classes(ref_y).to(device)
    m_te = C.metriques(te["y"], knn_voter(cl_te, s_te, k, poids_complet if pondere else un))
    return C.finaliser(dossier, nom, config, m_val, m_te)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rapide", action="store_true", help="essai : petit sous-ensemble, 1 époque")
    p.add_argument("--epoques", type=int, default=30)
    p.add_argument("--lot", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seulement", nargs="*", default=None, help="noms des expériences à lancer")
    args = p.parse_args()
    if args.rapide:
        args.epoques = 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Appareil : {device}")
    # Avec --rapide, tout va dans un dossier à part
    dossier_runs = os.path.join(C.RESULTATS, "_essai_rapide") if args.rapide else C.RESULTATS
    os.makedirs(dossier_runs, exist_ok=True)

    # Séparation entraînement / validation (blocs géographiques de 50 km)
    tout_tr, te = charger_donnees(args.rapide)
    masque_val = C.separer_validation(tout_tr["sequence"], tout_tr["latitude"],
                                      tout_tr["longitude"], tout_tr["y"])
    tr, val = C.garder(tout_tr, ~masque_val), C.garder(tout_tr, masque_val)
    assert not set(tr["sequence"]) & set(val["sequence"]), "une séquence est dans les deux"
    print(f"Entraînement {len(tr['y'])} | validation {len(val['y'])} | test {len(te['y'])}")
    print("Poids des classes :", dict(zip(C.PROVINCES, C.poids_classes(tr["y"]).numpy().round(2).tolist())))

    experiences = {
        "ref_geoclip_galerie_canada": lambda n, d: experience_reference(n, d, tr, val, te, device),
        "logreg_clip768": lambda n, d: experience_reseau(n, d, "clip", [], tr, val, te, device, args),
        "mlp2_clip768": lambda n, d: experience_reseau(n, d, "clip", [512, 128], tr, val, te, device, args),
        "mlp1_clip768": lambda n, d: experience_reseau(n, d, "clip", [512], tr, val, te, device, args),
        "mlp2_geoclip512": lambda n, d: experience_reseau(n, d, "geoclip", [512, 128], tr, val, te, device, args),
        "mlp1_geoclip512": lambda n, d: experience_reseau(n, d, "geoclip", [512], tr, val, te, device, args),
        "knn_clip768": lambda n, d: experience_knn(n, d, tr, val, te, device, [1, 5, 10, 20, 50, 100]),
    }

    resumes = []
    for nom, lancer in experiences.items():
        if args.seulement and nom not in args.seulement:
            continue
        dossier = os.path.join(dossier_runs, nom)
        fichier_resume = os.path.join(dossier, "resume.json")
        if os.path.exists(fichier_resume):
            # Déjà fait : on ne réévalue pas le test
            print(f"\n=== {nom} : déjà fait")
            with open(fichier_resume, encoding="utf-8") as f:
                resumes.append(json.load(f))
            continue
        os.makedirs(dossier, exist_ok=True)
        print(f"\n=== {nom}")
        t0 = time.time()
        resumes.append(lancer(nom, dossier))
        print(f"    ({time.time() - t0:.0f} s)")
        if device == "cuda":
            torch.cuda.empty_cache()

    C.ajouter_resultats(os.path.join(dossier_runs, "resultats.csv"), resumes)
    print("FIN")


if __name__ == "__main__":
    main()
