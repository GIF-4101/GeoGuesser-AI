import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = "datasets/osv5m"
DRY_RUN = True
WORKERS = 16

KEEP = {
    "Ontario", "British Columbia", "Alberta",
    "Quebec", "Saskatchewan", "Manitoba",
}

for split in ("train", "test"):
    df = pd.read_csv(f"{ROOT}/{split}_ca.csv", dtype=str, keep_default_na=False)

    garde = df[df["region"].isin(KEEP)]
    rejete = df[~df["region"].isin(KEEP)]
    keep_ids = set(garde["id"])

    print(f"\n=== {split} ===")
    print(f"CSV : {len(df)} -> {len(garde)} lignes gardées")
    print("Lignes retirées par région :")
    print(rejete["region"].replace("", "(vide)").value_counts().to_string())

    # 2. Nouveau CSV avec les provinces restantes
    if not DRY_RUN:
        garde.to_csv(f"{ROOT}/{split}_ca_6prov.csv", index=False)

    # 3. Images à supprimer : celles dont l'id n'est pas dans keep_ids
    dossier = f"{ROOT}/images/{split}"
    a_supprimer, nb_gardees = [], 0
    with os.scandir(dossier) as it:
        for e in it:
            if e.name.endswith(".jpg"):
                if e.name[:-4] in keep_ids:
                    nb_gardees += 1
                else:
                    a_supprimer.append(e.path)

    print(f"Images : {nb_gardees} gardées | {len(a_supprimer)} à supprimer")

    # Garde-fou : si aucune image ne correspond, les noms ne sont pas <id>.jpg
    # (ou les images ne sont pas dans ce dossier) -> on n'efface rien
    if nb_gardees == 0:
        print("ARRÊT : aucune image gardée, vérifiez les noms et le dossier.")
        continue

    if not DRY_RUN:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(os.remove, a_supprimer))
        print("Suppression terminée.")