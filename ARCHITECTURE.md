# Architecture Iris Pixel Art

```mermaid
flowchart LR
    A["Atlas · images et Git LFS"] --> B["LFM3-VL-2B · légendes et labels"]
    B -->|"checkpoints cumulatifs"| A
    A --> C["Notebooks · analyse et sélection des PNG"]
    A --> V["dataset-viewer · galerie Nuxt"]
    C -->|"paires PNG et TXT"| D["AI Toolkit · entraînement LoRA"]
    E["Iris-3B + encodeur Qwen3-VL"] --> D
    E --> F["AI Toolkit · moteur d’inférence CUDA"]
    D -->|"adaptateur safetensors"| F
    G["Modèle ou application cliente"] -->|"appel MCP stdio"| H["software · generate_sprite"]
    H -->|"HTTP local"| F
    F -->|"PNG RGB"| H
    H -->|"PNG et métadonnées, palette facultative"| G
    F --> I["CLIP · comparaison base / LoRA"]
```

| Composant | Rôle | Emplacement |
|---|---|---|
| Atlas | Source des images, taxonomies et exports d’annotations. Git sélectionne une révision et Git LFS fournit les fichiers. | [Accès Atlas](notebook/dataset/atlas_dataset.py) |
| LFM3‑VL‑2B | Produit une légende anglaise, des labels et une auto‑revue. SQLite enregistre l’avancement et le processus de sync publie les checkpoints sur Atlas. | [Pipeline dataset](notebook/dataset/README.md) |
| Entraînement | Vérifie l’empreinte des PNG, compose un canevas RGB et apprend un adaptateur LoRA à partir des légendes. Iris‑3B est le générateur d’images et Qwen3‑VL encode le prompt. | [Notebook d’entraînement](notebook/training/iris3b_sprite_lora.ipynb), [expérience en CLI](software/iris_experiment.py) |
| Inférence | AI Toolkit charge Iris et le LoRA facultatif sur le GPU. Le serveur MCP expose `generate_sprite` et peut ramener chaque pixel à une palette imposée après l’inférence. | [Serveur MCP](software/README.md) |
| Évaluation | Le même prompt, la même graine et les mêmes réglages sont utilisés avec Iris de base puis avec le LoRA. CLIP compare les PNG RGB produits. | [Évaluation CLIP](notebook/evaluating/clip_score/README.md) |

Les notebooks sont réunis sous [notebook/](notebook/README.md). Les outils d’inférence et d’expérimentation se trouvent dans [software/](software/README.md). Les poids et les sorties locales sont stockés séparément du code. Le pilote LoRA enregistre ses PNG d’entraînement, son manifeste, la configuration, les poids et le résultat CLIP sous `software/.local/experiments/`.

### Où vont les données

- **Atlas** reçoit les snapshots d’annotations. Un snapshot associe une révision des images, les légendes et les labels, et les données utiles à la reprise. Le pilote vérifie le SHA‑256 des images avant de les utiliser.
- **WSL** héberge l’environnement CUDA, les poids locaux d’Iris‑3B, Qwen3‑VL et CLIP. Les notebooks et le MCP peuvent partager ces poids. Le GPU traite à tour de rôle l’annotation, l’entraînement ou l’inférence selon les jobs lancés.
- **Le client MCP** reçoit un PNG et ses métadonnées. Le LoRA utilisé est fixé par `IRIS_LORA_PATH` au démarrage du serveur. La palette s’applique à la sortie RGB de la génération.

## Pilote LoRA et comparaison

Sur Linux ou WSL 2, après avoir installé AI Toolkit et configuré les poids locaux Iris et Qwen, installe le groupe Python `experiment`. Le dossier passé à `prepare` doit être neuf. La préparation lit les PNG déjà présents dans un checkout Atlas existant et choisit le dernier export LFM3 de chaque run visible à cette révision.

```bash
bash software/setup.sh --experiment
python_mcp=software/.local/mcp/bin/python
work=software/.local/experiments/lfm3-pilot-01
"$python_mcp" software/iris_experiment.py prepare "$work"
"$python_mcp" software/iris_experiment.py train "$work" --steps 240
"$python_mcp" software/iris_experiment.py evaluate "$work" --prompts 8
```

`evaluate` attend un dossier local CLIP ViT‑B/32, configurable avec `--clip`. La comparaison utilise le score `100 × max(0, cosinus CLIP)` et un bootstrap apparié sur les prompts. Le score mesure l’accord image–texte. Une mesure plus robuste demande davantage de prompts et plusieurs graines.

Pour récupérer le checkpoint CLIP utilisé par le pilote :

```bash
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart"
"$data_dir/ai-toolkit/venv/bin/hf" download openai/clip-vit-base-patch32 \
  --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --include '*.json' --include merges.txt --include pytorch_model.bin \
  --local-dir "$data_dir/models/clip-vit-base-patch32"
```

Le fichier `summary.csv` contient le score moyen et le delta. `scores.csv` contient les scores par image, et `comparison.png` permet de vérifier visuellement les paires.

### Résultat du pilote du 30 novembre 2026

Le LoRA de rang 16 a été entraîné pendant 240 étapes sur 192 sprites provenant de neuf collections de la révision Atlas `28160375334de3dac0a27bbbcb1a109d2085f7ca`. Il a été comparé à Iris‑3B de base sur huit prompts, avec la graine 42, des images de 96 × 96, 12 étapes de génération et sans palette imposée.

| Modèle | Score CLIP moyen |
|---|---:|
| Iris‑3B de base | 23,92 |
| Iris‑3B + LoRA LFM3 | 25,41 |

Le delta moyen est de **+1,49 point**, avec un intervalle bootstrap apparié à 95 % de **+0,53 à +2,62** sur ces huit prompts. Sept paires sur huit s’améliorent. Ce pilote utilise une seule graine.
