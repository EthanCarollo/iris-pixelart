# Dataset `training`

Le fichier `training.csv` est un manifeste séparé pour tes propres annotations. Ajoute une ligne par image :

- `image_path` : chemin de l'image, relatif à ce dossier (par exemple `images/sprite-001.png`)
- `label` : classe ou catégorie à apprendre
- `split` : `train`, `validation` ou `test`
- `notes` : commentaire facultatif

Place les images dans un sous-dossier `images/`, puis ouvre `training.csv` dans le Dataset Viewer pour parcourir les annotations.

Le viewer indexe le dépôt Atlas en SSH et sert les images depuis Git LFS à la demande. L’index local est écrit dans `atlas/`, ignoré par Git ; le corpus n’est pas copié dans le dépôt du projet.
