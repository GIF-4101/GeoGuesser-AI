# Étape 3 : affinage. On dégèle les N derniers blocs de CLIP (sur 24) et on les
# entraîne avec la tête MLP. CLIP s'adapte ainsi lui-même à la tâche.
#
# Ce qui est entraîné (le reste de CLIP reste gelé) :
#   - les N derniers blocs du transformeur de vision
#   - post_layernorm et la projection 1024 -> 768
#   - la tête 768 -> 512 -> 128 -> 6, qui part du meilleur MLP de l'étape 2
#     (au départ, le modèle donne donc exactement les résultats de ce MLP)
#
# Choix :
#   - taux d'apprentissage 1e-5 pour CLIP (on le bouge doucement) et 1e-4 pour la tête,
#     montée progressive sur 100 pas puis décroissance en cosinus
#   - 4 Go de mémoire GPU : partie gelée en float16, partie entraînée en float32,
#     calcul en précision mixte (autocast + GradScaler), lots de 16 avec gradients
#     accumulés sur 4 lots (lot effectif de 64)
#   - augmentations légères à l'entraînement : recadrage et couleur, pas de miroir
#     (il inverserait le texte des panneaux et le côté de la route)
#   - meilleure époque choisie en validation, test évalué une seule fois à la fin
#   - checkpoint régulier : relancer la même commande reprend où on était
#
# Usage :
#   python etape3_affiner_clip.py --n_blocs 3          # modèle final (~2 h sur RTX 3050)
#   python etape3_affiner_clip.py --n_blocs 3 --rapide # essai : 100 images, 1 époque
#
# Il faut d'abord avoir fait l'étape 1 et l'expérience mlp2_clip768 de l'étape 2.
# Sorties dans resultats/affine_clip_N<N>/ : config.json, metrics.csv, dernier.pt,
# meilleur.pt, matrices de confusion, resume.json ; une ligne dans resultats.csv.

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from transformers import CLIPImageProcessor, CLIPModel

import commun as C

# Moyenne et écart-type des pixels utilisés par CLIP
CLIP_MOYENNE = [0.48145466, 0.4578275, 0.40821073]
CLIP_ECART = [0.26862954, 0.26130258, 0.27577711]


def transformation_entrainement():
    # Augmentations : carré aléatoire couvrant 50 à 90 % de l'image, redimensionné en
    # 224 x 224, puis petites variations de luminosité, contraste, saturation, teinte
    return T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(224, scale=(0.5, 0.9), ratio=(0.9, 1.1),
                            interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(CLIP_MOYENNE, CLIP_ECART),
    ])


class Images(Dataset):
    # Entraînement : augmentations. Validation et test : prétraitement standard de CLIP.
    def __init__(self, ids, y, dossier, transfo=None, processeur=None):
        self.ids, self.y, self.dossier = ids, y, dossier
        self.transfo, self.processeur = transfo, processeur

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.dossier, f"{self.ids[i]}.jpg")) as im:
            im = im.convert("RGB")
            if self.transfo is not None:
                x = self.transfo(im)
            else:
                x = self.processeur(images=im, return_tensors="pt")["pixel_values"][0]
        return x, int(self.y[i])


class OrdreFixe(torch.utils.data.Sampler):
    # Donne les images dans un ordre choisi d'avance (utile pour reprendre une époque)
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class ClipAffine(nn.Module):
    # image -> CLIP vision -> projection 768 -> tête -> 6 scores
    def __init__(self, n_blocs, tete):
        super().__init__()
        clip = CLIPModel.from_pretrained(C.NOM_CLIP)
        self.vision = clip.vision_model
        self.projection = clip.visual_projection
        del clip  # la partie texte ne sert pas
        self.tete = tete

        # Tout CLIP en float16 et gelé
        self.vision.half()
        self.projection.half()
        for p in list(self.vision.parameters()) + list(self.projection.parameters()):
            p.requires_grad = False

        # Puis on dégèle (et remet en float32) ce qu'on entraîne
        self.modules_entraines = nn.ModuleList(
            list(self.vision.encoder.layers[-n_blocs:]) if n_blocs > 0 else [])
        self.modules_entraines.append(self.vision.post_layernorm)
        self.modules_entraines.append(self.projection)
        for m in self.modules_entraines:
            m.float()
            for p in m.parameters():
                p.requires_grad = True

    def forward(self, x):
        # pooler_output = jeton [CLS] du dernier bloc, après post_layernorm
        v = self.projection(self.vision(pixel_values=x).pooler_output)
        return self.tete(v.float())

    def etat_entraine(self):
        # On ne sauvegarde que les paramètres entraînés (le reste vient de CLIP)
        noms = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: t for n, t in self.state_dict().items() if n in noms}


@torch.no_grad()
def evaluer(model, chargeur, device):
    # Renvoie (vraies provinces, provinces prédites)
    model.eval()
    preds, vrais = [], []
    for x, y in chargeur:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x.to(device, non_blocking=True).half())
        preds.append(logits.argmax(1).cpu())
        vrais.append(y)
    return torch.cat(vrais).numpy(), torch.cat(preds).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_blocs", type=int, default=3, help="nombre de derniers blocs de CLIP dégelés")
    p.add_argument("--epoques", type=int, default=3)
    p.add_argument("--lot", type=int, default=16)
    p.add_argument("--accumulation", type=int, default=4, help="lot effectif = lot x accumulation")
    p.add_argument("--lr_clip", type=float, default=1e-5)
    p.add_argument("--lr_tete", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100, help="pas de montée du taux d'apprentissage")
    p.add_argument("--checkpoint_tous", type=int, default=500, help="pas entre deux checkpoints")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rapide", action="store_true", help="essai : 100 images, 1 époque")
    args = p.parse_args()
    if args.rapide:
        args.epoques, args.checkpoint_tous, args.warmup = 1, 2, 2

    if not torch.cuda.is_available():
        print("Pas de GPU : arrêt")
        return
    device = "cuda"
    torch.manual_seed(C.GRAINE)

    nom = f"affine_clip_N{args.n_blocs}"
    dossier_runs = os.path.join(C.RESULTATS, "_essai_rapide") if args.rapide else C.RESULTATS
    dossier = os.path.join(dossier_runs, nom)
    if os.path.exists(os.path.join(dossier, "resume.json")):
        print(f"{nom} est déjà terminé : on ne réévalue pas le test")
        return
    os.makedirs(dossier, exist_ok=True)

    # Données : mêmes étiquettes et même validation qu'à l'étape 2
    def etiquettes(split):
        d = C.charger_vecteurs(split)
        return {k: d[k] for k in ("id", "y", "sequence", "latitude", "longitude")}

    tout, te = etiquettes("train"), etiquettes("test")
    masque_val = C.separer_validation(tout["sequence"], tout["latitude"], tout["longitude"], tout["y"])
    tr, val = C.garder(tout, ~masque_val), C.garder(tout, masque_val)
    if args.rapide:
        rng = np.random.default_rng(C.GRAINE)
        tr = C.garder(tr, np.sort(rng.choice(len(tr["y"]), 100, replace=False)))
        val = C.garder(val, np.sort(rng.choice(len(val["y"]), 50, replace=False)))
        te = C.garder(te, np.sort(rng.choice(len(te["y"]), 50, replace=False)))
    print(f"Entraînement {len(tr['y'])} | validation {len(val['y'])} | test {len(te['y'])}")

    processeur = CLIPImageProcessor.from_pretrained(C.NOM_CLIP)
    dossier_tr = os.path.join(C.DONNEES, "images_train")
    ds_tr = Images(tr["id"], tr["y"], dossier_tr, transfo=transformation_entrainement())

    def chargeur_eval(d, dossier_images):
        return DataLoader(Images(d["id"], d["y"], dossier_images, processeur=processeur),
                          batch_size=64, num_workers=args.workers, pin_memory=True)

    # Modèle : CLIP + tête qui part du meilleur MLP de l'étape 2
    tete_initiale = os.path.join(dossier_runs, "mlp2_clip768", "meilleur.pt")
    tete = C.construire_reseau(768, [512, 128])
    tete.load_state_dict(torch.load(tete_initiale, weights_only=False)["etat"])
    model = ClipAffine(args.n_blocs, tete).to(device)
    n_entraines = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres entraînés : {n_entraines / 1e6:.1f} M "
          f"(sur {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M)")

    # Deux groupes de paramètres, chacun avec son taux d'apprentissage
    params_clip = [p for m in model.modules_entraines for p in m.parameters()]
    optim = torch.optim.AdamW([
        {"params": params_clip, "lr": args.lr_clip},
        {"params": list(model.tete.parameters()), "lr": args.lr_tete},
    ], weight_decay=args.weight_decay)
    lots_par_epoque = math.ceil(len(ds_tr) / args.lot)
    pas_par_epoque = math.ceil(lots_par_epoque / args.accumulation)
    pas_total = pas_par_epoque * args.epoques

    def facteur_lr(pas):
        # Montée linéaire pendant `warmup` pas, puis décroissance en cosinus jusqu'à 0
        if pas < args.warmup:
            return (pas + 1) / args.warmup
        avance = (pas - args.warmup) / max(1, pas_total - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, avance)))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, facteur_lr)
    scaler = torch.amp.GradScaler("cuda")  # empêche les petits gradients float16 de devenir 0
    critere = nn.CrossEntropyLoss(weight=C.poids_classes(tr["y"]).to(device))  # perte pondérée

    config = {"type": "affinage_clip", "n_blocs": args.n_blocs, "tete": "768-512-128-6",
              "tete_initiale": "mlp2_clip768/meilleur.pt", "n_images_entrainement": int(len(tr["y"])),
              "epoques": args.epoques, "lot": args.lot, "accumulation": args.accumulation,
              "lot_effectif": args.lot * args.accumulation,
              "lr_clip": args.lr_clip, "lr_tete": args.lr_tete, "weight_decay": args.weight_decay,
              "warmup": args.warmup, "planification_lr": "warmup lineaire puis cosinus",
              "augmentations": "RandomResizedCrop(scale 0.5-0.9, ratio 0.9-1.1), ColorJitter(0.2,0.2,0.2,0.02), pas de flip",
              "precision": "CLIP gele en float16, parametres entraines en float32, autocast float16",
              "critere_choix": "precision_balancee en validation", "validation": C.VALIDATION,
              "rapide": args.rapide}
    with open(os.path.join(dossier, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # Reprise si un checkpoint existe
    chemin_dernier = os.path.join(dossier, "dernier.pt")
    chemin_meilleur = os.path.join(dossier, "meilleur.pt")
    etat = {"epoque": 1, "lots_faits": 0, "meilleure": -1.0, "meilleure_epoque": None, "epoque0_faite": False}
    if os.path.exists(chemin_dernier):
        ck = torch.load(chemin_dernier, weights_only=False)
        model.load_state_dict(ck["modele"], strict=False)  # seulement les paramètres entraînés
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        etat = ck["etat"]
        print(f"Reprise : époque {etat['epoque']}, lot {etat['lots_faits']}/{lots_par_epoque}")

    def sauver(chemin):
        # Fichier temporaire puis renommage : jamais de checkpoint à moitié écrit
        tmp = chemin + ".tmp"
        torch.save({"modele": model.etat_entraine(), "optim": optim.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "etat": etat, "config": config}, tmp)
        os.replace(tmp, chemin)

    chemin_metrics = os.path.join(dossier, "metrics.csv")
    if not os.path.exists(chemin_metrics):
        with open(chemin_metrics, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoque", "perte_train", "precision_val", "precision_balancee_val"]
                                   + [f"val_{p}" for p in C.PROVINCES] + ["minutes"])

    def noter(ep, perte, m, minutes):
        with open(chemin_metrics, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, "" if perte is None else f"{perte:.5f}", f"{m['precision']:.5f}",
                                    f"{m['precision_balancee']:.5f}"]
                                   + [f"{m['par_province'][p]:.5f}" for p in C.PROVINCES] + [f"{minutes:.1f}"])

    charg_val = chargeur_eval(val, dossier_tr)

    # Époque 0 : avant l'entraînement, on doit retrouver le score du MLP de l'étape 2
    if not etat["epoque0_faite"]:
        t0 = time.time()
        m = C.metriques(*evaluer(model, charg_val, device))
        print(f"Époque 0 (sans affinage) : val balancée {m['precision_balancee'] * 100:.1f} %", flush=True)
        noter(0, None, m, (time.time() - t0) / 60)
        etat.update(epoque0_faite=True, meilleure=m["precision_balancee"], meilleure_epoque=0)
        sauver(chemin_meilleur)

    # Boucle d'entraînement
    lots_cette_session = 0
    while etat["epoque"] <= args.epoques:
        ep = etat["epoque"]
        # Ordre aléatoire de l'époque fixé par une graine : le même après une reprise
        g = torch.Generator().manual_seed(C.GRAINE + ep)
        ordre = torch.randperm(len(ds_tr), generator=g).tolist()
        debut = etat["lots_faits"] * args.lot
        chargeur = DataLoader(ds_tr, batch_size=args.lot, sampler=OrdreFixe(ordre[debut:]),
                              num_workers=args.workers, pin_memory=True)

        model.train()
        model.vision.eval()  # CLIP n'a pas de dropout : on garde son comportement normal
        t0 = time.time()
        somme, n_vus = etat.get("somme_perte", 0.0), etat.get("n_vus", 0)
        optim.zero_grad(set_to_none=True)
        for x, y in chargeur:
            x, y = x.to(device, non_blocking=True).half(), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                perte = critere(model(x), y)
            # Divisé par `accumulation` : 4 lots de 16 donnent le gradient moyen d'un lot de 64
            scaler.scale(perte / args.accumulation).backward()
            etat["lots_faits"] += 1
            lots_cette_session += 1
            somme += perte.item() * len(y)
            n_vus += len(y)

            fin_epoque = etat["lots_faits"] == lots_par_epoque
            if etat["lots_faits"] % args.accumulation == 0 or fin_epoque:
                # Mise à jour des poids (sautée si un gradient est infini)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                pas = sched.last_epoch
                if pas % 50 == 0:
                    vitesse = lots_cette_session * args.lot / (time.time() - t0)
                    reste = (lots_par_epoque - etat["lots_faits"]) * args.lot / max(vitesse, 1e-6)
                    print(f"  époque {ep} | lot {etat['lots_faits']}/{lots_par_epoque} | perte moy. "
                          f"{somme / n_vus:.4f} | {vitesse:.1f} img/s | reste ~{reste / 60:.0f} min "
                          f"| GPU max {torch.cuda.max_memory_allocated() / 1e9:.2f} Go", flush=True)
                if pas % args.checkpoint_tous == 0 and not fin_epoque:
                    etat.update(somme_perte=somme, n_vus=n_vus)
                    sauver(chemin_dernier)

        # Fin d'époque : validation, meilleur modèle, checkpoint
        perte_ep = somme / max(n_vus, 1)
        m = C.metriques(*evaluer(model, charg_val, device))
        minutes = (time.time() - t0) / 60
        print(f"Époque {ep} terminée en {minutes:.0f} min | perte train {perte_ep:.4f} | "
              f"val précision {m['precision'] * 100:.1f} % | val balancée {m['precision_balancee'] * 100:.1f} %",
              flush=True)
        noter(ep, perte_ep, m, minutes)
        etat.update(epoque=ep + 1, lots_faits=0, somme_perte=0.0, n_vus=0)
        if m["precision_balancee"] > etat["meilleure"]:
            etat.update(meilleure=m["precision_balancee"], meilleure_epoque=ep)
            sauver(chemin_meilleur)
        sauver(chemin_dernier)
        model.train()

    # Fin : on recharge la meilleure époque (selon la validation) et on évalue le test une fois
    print(f"Meilleure époque : {etat['meilleure_epoque']} (val balancée {etat['meilleure'] * 100:.1f} %)")
    model.load_state_dict(torch.load(chemin_meilleur, weights_only=False)["modele"], strict=False)
    m_val = C.metriques(*evaluer(model, charg_val, device))
    m_te = C.metriques(*evaluer(model, chargeur_eval(te, os.path.join(C.DONNEES, "images_test")), device))
    C.finaliser(dossier, nom, config, m_val, m_te,
                {"meilleure_epoque": etat["meilleure_epoque"],
                 "memoire_gpu_max_go": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    with open(os.path.join(dossier, "resume.json"), encoding="utf-8") as f:
        C.ajouter_resultats(os.path.join(dossier_runs, "resultats.csv"), [json.load(f)])
    print("FIN")


if __name__ == "__main__":  # obligatoire sous Windows (workers du DataLoader)
    main()
