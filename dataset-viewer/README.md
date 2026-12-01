---
title: Iris Qwen3.8 Annotation Viewer
sdk: docker
app_port: 7860
---

# Dataset Viewer · Nuxt + Vue

Visualiseur Nuxt pour le dépôt Atlas [`sprite-pixelart-dataset`](https://atlas.methil.group/datasets/sprite-pixelart-dataset). Les images viennent du clone Git Atlas et les objets LFS sont hydratés à la demande.

## Lancer l'application

Depuis ce dossier :

```sh
npm install
npm run dev
```

Le démarrage synchronise l’index depuis Atlas en SSH, puis lance Nuxt. Git, Git LFS, Python 3 et une clé SSH autorisée sur Atlas sont requis.

## Dataset Atlas

Le dépôt par défaut est `ssh://git@atlas.methil.group:2222/sprite-pixelart-dataset.git`. Le code réutilise `notebook/dataset/atlas_dataset.py` et son clone dans `notebook/dataset/atlas_work/sprite-pixelart-dataset`. Les variables facultatives sont dans `.env.example` : `ATLAS_DATASET_SSH`, `ATLAS_DATASET_DIR` et `ATLAS_REVISION`.

`npm run dev`, `npm run preview` et `npm run atlas:sync` actualisent le clone et reconstruisent l’index de métadonnées. Le viewer n’hydrate pas tout le corpus : il télécharge un objet Git LFS uniquement lorsqu’une image est ouverte. L’index est enregistré dans `datasets/atlas/`, ignoré par Git.

Le panneau **Répartition globale du dataset** présente les tags structurés des annotations et les caractéristiques présentes dans les légendes Atlas : forme, vue, pose/action, fond, dimensions, type d’image et collection. Le champ de rôle de jeu est exclu ; « character » s’affiche comme « humanoid » pour la forme du sujet.

## Fichiers locaux

Tu peux aussi choisir ou déposer un fichier CSV, TSV ou JSON. Le tableau permet de rechercher dans toutes les colonnes et de parcourir les résultats par pages de 100. Les données locales sont lues par le navigateur et ne sont envoyées à aucun serveur.

Pour les fichiers JSON, le visualiseur accepte un tableau d'objets, un objet contenant un tableau `data` ou `rows`, ou un objet unique.

Le dossier `datasets/` contient le manifeste de départ `training.csv` pour annoter des images.


## Naviguer dans les annotations Qwen3.8

La page **Annotations Qwen3.8** affiche les images Atlas et leurs captions sous forme de cartes, avec filtres par type, sujet, qualité et besoin de rework. Elle lit le JSONL local ou celui inclus dans le paquet du Space.

Pour préparer la publication privée, depuis ce dossier :

```sh
python deploy_hf_space.py
```

Pour publier le paquet préparé sur un Space **privé** Hugging Face :

```sh
python deploy_hf_space.py --deploy
```

Le script inclut l’index et le snapshot d’annotations au paquet du Space. `HF_TOKEN` sert uniquement à publier le Space ; pour charger ses images depuis Atlas, configure le secret de lecture `ATLAS_TOKEN`. Le dépôt Atlas n’est pas publié par ce script.
