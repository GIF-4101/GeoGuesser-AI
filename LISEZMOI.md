# Prédire la province canadienne d'une photo de rue

Code source du projet (cours d'introduction à l'apprentissage automatique, Université Laval).
Entrée : seulement l'image. Sortie : une des 6 provinces (Ontario, Colombie-Britannique,
Alberta, Québec, Saskatchewan, Manitoba).

Le projet a deux parties :

- `partie_clip/` : CLIP pré-entraîné (ViT-L/14) + classifieurs, puis affinage des derniers blocs de CLIP
- partie ResNet : ResNet entraîné de zéro sur les mêmes images (code fourni par l'autre partie de l'équipe)

## Structure

```
remise/
├── LISEZMOI.md
├── requirements.txt
└── partie_clip/
    ├── commun.py                    chemins, provinces, séparation de la validation, métriques
    ├── etape1_extraire_vecteurs.py  images -> vecteurs CLIP (768) et GeoCLIP (512), une seule fois
    ├── etape2_classifieurs.py       référence GeoCLIP, régression logistique, MLP, kNN sur les vecteurs
    ├── etape3_affiner_clip.py       affinage : dégeler les N derniers blocs de CLIP + tête MLP
    └── predire_province.py          utiliser le modèle final sur de nouvelles images
```

## Données

Photos d'OSV-5M filtrées au Canada : 80 948 images d'entraînement, 7 768 de test. Elles ne
sont pas incluses. Le code qui filtre OSV-5M au Canada est dans la partie ResNet.

Les scripts cherchent les données dans `remise/donnees/` :

```
donnees/
├── train.csv, test.csv       colonnes utilisées : id, region (la cible), sequence, latitude, longitude
├── images_train/<id>.jpg
└── images_test/<id>.jpg
```



## Ordre d'exécution

Depuis le dossier `partie_clip/` :

```
python etape1_extraire_vecteurs.py      # ~30 min : vecteurs de toutes les images
python etape2_classifieurs.py           # ~2 min : 7 classifieurs
python etape3_affiner_clip.py --n_blocs 3   # ~2 h : modèle final
python predire_province.py --images ../donnees/images_test --csv ../donnees/test.csv
```

Chaque script a un mode d'essai rapide (`--limite 100` pour l'étape 1, `--rapide` pour les
étapes 2 et 3). Les étapes 1 et 3 reprennent où elles étaient si on les relance après un
plantage.

