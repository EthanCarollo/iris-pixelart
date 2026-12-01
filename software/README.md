# Iris‑3B via MCP

Le serveur expose l’outil `generate_sprite` à un client MCP par **stdio**. Il lance le moteur local d’AI Toolkit au premier appel, garde le modèle chargé pour les appels suivants et renvoie le PNG ainsi que son chemin. Iris‑3B génère directement en RGB. Le LoRA sprites est facultatif. [Intégration Iris‑3B dans AI Toolkit](https://github.com/ostris/ai-toolkit/tree/main/extensions_built_in/diffusion_models/iris3b)

## Installation

Sur Linux ou WSL 2 avec un GPU NVIDIA, un pilote compatible CUDA 13 et `uv`, lance depuis la racine du projet :

```bash
bash software/setup.sh --install-engine --download-models
```

La commande crée l’environnement MCP, installe la révision d’AI Toolkit utilisée sur Modal pour une nouvelle installation et télécharge Iris et son encodeur texte (environ 21 Go de poids). Elle réutilise le cache Hugging Face. Le serveur découvre les modèles dans `${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart/models`. AI Toolkit est installé dans le même dossier de données, sur le système de fichiers Linux sous WSL.

Pour réutiliser un AI Toolkit déjà installé, lance `bash software/setup.sh` et renseigne `IRIS_AI_TOOLKIT_DIR` et `IRIS_ENGINE_PYTHON` dans `software/.env`. Le moteur doit disposer de l’extension Inference Engine et prendre en charge `iris3b`. [Documentation du moteur](https://github.com/ostris/ai-toolkit/tree/main/extensions_built_in/inference_engine)

Si tu as déjà les poids, utilise `--install-engine` seul et renseigne les chemins dans `software/.env` :

- `IRIS_MODEL_DIR` avec le dossier qui contient `config.yaml` et `model.safetensors`.
- `IRIS_TEXT_ENCODER_DIR` avec le dossier local de Qwen3‑VL‑4B‑Instruct, ses poids safetensors, son `config.json` et son `tokenizer.json`. Sans variable, le serveur essaie le chemin local indiqué dans le YAML d’Iris, puis le dossier créé par l’installation.
- `IRIS_LORA_PATH` avec le chemin du fichier `.safetensors` si tu veux utiliser ton LoRA pixel art.

Sous WSL, utilise des chemins Linux, par exemple `/mnt/c/Models/iris-3b`. Les chemins relatifs partent de `software/`. Le moteur charge les poids depuis le disque en mode hors ligne. Le réglage `IRIS_OFFLOAD` vaut `1.0` par défaut et transfère les couches vers la RAM système pour limiter la VRAM.

L’encodeur texte Qwen3‑VL est chargé avec ses poids BF16 sans quantification. Le transformeur Iris utilise QFloat8.

### Activer le LoRA privé

Une fois le checkpoint publié, télécharge-le avec un compte ayant accès au dépôt privé.

```bash
hf_cli="${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart/ai-toolkit/venv/bin/hf"
"$hf_cli" auth login
"$hf_cli" download ethanzxv/Sharm-Iris-PixelArt-LFM3-20261130 adapter_model.safetensors \
  --local-dir software/.local/models/lfm3
```

Ajoute `IRIS_LORA_PATH=./.local/models/lfm3/adapter_model.safetensors` à `software/.env`, puis relance le serveur MCP depuis ton client. Les métadonnées des générations affichent le nom de l’adapter configuré.

## Brancher un client

Sur Linux, configure le programme du serveur MCP avec `/chemin/vers/iris-pixelart/software/.local/mcp/bin/python` et passe le chemin absolu de `software/iris_mcp.py` en argument.

Avec Codex, depuis la racine du projet :

```bash
codex mcp add iris-pixelart -- "$PWD/software/.local/mcp/bin/python" "$PWD/software/iris_mcp.py"
```

Pour laisser au premier chargement le temps de finir, règle `tool_timeout_sec = 600` dans la section `[mcp_servers.iris-pixelart]` de la configuration Codex. Si ton client a un délai équivalent, règle-le aussi.

Pour un client Windows qui lance le serveur dans WSL :

```json
{
  "mcpServers": {
    "iris-pixelart": {
      "command": "wsl.exe",
      "args": [
        "-d", "Ubuntu", "--",
        "/home/ton-nom/iris-pixelart/software/.local/mcp/bin/python",
        "/home/ton-nom/iris-pixelart/software/iris_mcp.py"
      ]
    }
  }
}
```

Après la connexion, appelle `generate_sprite` avec un prompt. Les autres arguments sont facultatifs. La largeur et la hauteur doivent être des multiples de 16 entre 32 et 512 pixels.

```json
{
  "prompt": "A small green frog mage holding a staff, front view, pixel art sprite on a plain white background.",
  "width": 96,
  "height": 96,
  "seed": 42
}
```

Les PNG sont enregistrés sous `software/.local/generated/`. Les journaux du moteur sont sous `software/.local/runs/`. Le premier appel peut prendre quelques minutes pendant le chargement des poids.

Le serveur utilise 30 étapes de génération par défaut et accepte jusqu’à 100. Le test rapide ci-dessous utilise 12 étapes pour vérifier la connexion et le PNG. Pour examiner le rendu, compare des images avec les mêmes dimensions, la même graine et le même nombre d’étapes. [Réglages de référence d’Iris](https://huggingface.co/speridlabs/iris-3b#examples)

### Imposer une palette

Ajoute `palette` à l’appel MCP avec 1 à 256 valeurs `#RRGGBB`. Voici un exemple avec un fond blanc et trois nuances pour le sprite.

```json
{
  "prompt": "A green frog mage holding a staff on a white background, pixel art sprite.",
  "palette": ["#FFFFFF", "#182D1A", "#52AC54", "#A2DF70"]
}
```

Le serveur ramène chaque pixel à une couleur autorisée, sans tramage. La même image RGB est renvoyée dans MCP et enregistrée sur disque. Les métadonnées `colors_used` indiquent les couleurs présentes. Une palette fixe les couleurs disponibles, et chaque image utilise celles dont elle a besoin. Inclure le blanc permet de conserver un fond blanc.

Pour vérifier que ton client peut se connecter et trouver l’outil, sans charger les modèles :

```bash
software/.local/mcp/bin/python software/smoke.py --connect-only
```

Pour vérifier la chaîne complète, génère une image rectangulaire en passant par MCP :

```bash
software/.local/mcp/bin/python software/smoke.py --width 96 --height 160
```

Ajoute `--expect-lora adapter_model.safetensors` si le LoRA final est configuré. Pour vérifier aussi la palette :

```bash
software/.local/mcp/bin/python software/smoke.py \
  --color '#FFFFFF' --color '#182D1A' --color '#52AC54' --color '#A2DF70'
```

## Entraîner et publier le LoRA sur Modal

Le run du 30 novembre utilise les snapshots LFM3 de la révision Atlas indiquée dans `dataset.json`. La préparation conserve les pixels d’origine et ajoute une marge jusqu’au multiple de 16 supérieur, avec un côté de 256 px maximum. Elle répartit les exemples par famille d’assets et tranche de taille, limite la contribution de chaque collection et vérifie chaque PNG contre le SHA-256 Atlas.

```bash
uv run --project software --group experiment --python 3.13 \
  python software/iris_experiment.py prepare \
  software/.local/training/iris-lfm3-20261130-multires \
  --images 6800 --max-side 256
```

Pour couvrir les familles rares du snapshot LFM3, complète le lot avec les packs d’interface, de tuiles, de décors et d’effets de la même révision Atlas. Les exemples ajoutés remplacent autant d’images du lot initial et leur provenance est enregistrée dans le manifeste.

```bash
uv run --project software --group experiment --python 3.13 \
  python software/iris_experiment.py supplement \
  software/.local/training/iris-lfm3-20261130-release \
  --source-work software/.local/training/iris-lfm3-20261130-multires
```

`software/modal_iris_training.py` installe AI Toolkit au commit épinglé, entraîne sur A100-80GB et sauvegarde le checkpoint sur un volume Modal. Pour Iris V1.1, le transformeur et l’encodeur texte sont tous deux en BF16 non quantifié; le LoRA est entraîné sur le corpus DeepSeek synchronisé avec Atlas. Le benchmark compare Iris base au LoRA en 64×64, 96×96, 96×160 et 256×160. La publication peut se faire en public ou en privé. Le secret Modal Hugging Face est utilisé pour l’upload.

Un passage de calibration de 100 étapes, sans benchmark ni publication, peut mesurer le débit avant le run complet :

```bash
HF_TOKEN="$HF_TOKEN" modal run --profile ethancarollo software/modal_iris_training.py \
  --work software/.local/training/iris-deepseek-11523-v11-20261201 \
  --run-label iris-pixelart-v1-1-20261201 \
  --repo-id ethanzxv/Sharm-Iris-PixelArt-V1.1-20261201 \
  --steps 100 --train-only --gpu-timeout 1200
```

Une fois la calibration terminée, lance l’epoch complet du corpus préparé. `--gpu-timeout 14400` borne le temps total de la fonction A100, entraînement et benchmark compris. Les captions et images sources restent sur Atlas; seul un résumé agrégé expurgé est joint au dépôt du modèle.

```bash
modal run --profile ethancarollo software/modal_iris_training.py \
  --work software/.local/training/iris-deepseek-11523-v11-20261201 \
  --run-label iris-pixelart-v1-1-20261201 \
  --repo-id ethanzxv/Sharm-Iris-PixelArt-V1.1-20261201 \
  --public-repo --gpu-timeout 14400
```

## Iris Atlas 46k

Le corpus cible contient 46 000 sprites annotés par LFM3. La préparation filtre les images à retravailler, les écrans, les planches, les images uniformes et les doublons exacts. La sélection alterne les familles et les tranches de taille, avec un plafond d’environ 17 % par collection. Le manifeste enregistre les dimensions, la répartition des familles, les droits déclarés et la révision Atlas.

Sur la révision `d7ede5819e1a`, le corpus final compte 46 000 images, dont 707 issues des packs complémentaires, et 242 tailles de canevas. Les dossiers de The King of Fighters totalisent 19 227 images dans ce corpus. Le pilote ramène cette série à 1 133 images sur 6 800 et conserve les tuiles, effets, décors et interfaces sélectionnés.

```bash
atlas_work=software/.local/training/iris-atlas-46k
run_work=software/.local/training/iris-atlas-46k-mix
uv run --project software --group experiment --python 3.13 \
  python software/iris_experiment.py prepare "$atlas_work" \
  --images 46000 --max-side 256 --curated
uv run --project software --group experiment --python 3.13 \
  python software/iris_experiment.py supplement "$run_work" \
  --source-work "$atlas_work" --curated
```

Le sprite garde sa taille native. La marge le centre sur un canevas dont la largeur et la hauteur sont des multiples de 16. Le modèle apprend sur du RGB. Les sources transparentes sont compositées sur blanc et leur légende est ajustée. Un PNG avec canal alpha demande une étape de détourage distincte.

On part d’Iris-3B avec un nouveau LoRA rang 16 et un taux d’apprentissage de `5e-5`. L’entraînement et les sauvegardes du LoRA utilisent BF16. L’encodeur texte Qwen3‑VL reste gelé en BF16 sans quantification pendant l’entraînement et le benchmark. Le transformeur Iris utilise QFloat8. Un passage de 300 étapes mesure le débit et la VRAM avec le corpus réel. Pour un passage complet, le batch de 1 donne une mise à jour par image. Les checkpoints et l’état de l’optimiseur sont enregistrés toutes les 500 étapes.

```bash
modal run --profile ethancarollo software/modal_iris_training.py \
  --work "$run_work" --run-label iris-atlas-46k \
  --steps 300 --train-only --gpu-timeout 1200
```

Le run complet peut rester sur le volume Modal pour revue. Définis `IRIS_TRAIN_TIMEOUT` selon le débit mesuré et le budget autorisé. Aucune valeur n’est fournie par défaut dans la commande suivante.

```bash
modal run --detach --profile ethancarollo software/modal_iris_training.py \
  --work "$run_work" --run-label iris-atlas-46k \
  --train-only --gpu-timeout "${IRIS_TRAIN_TIMEOUT:?renseigner la durée en secondes}"
```

Le benchmark génère les mêmes prompts avec les mêmes graines pour Iris base, le nouveau LoRA et l’adaptateur à 6 800 étapes du 30 novembre. Il couvre 64×64, 96×96, 96×160 et 256×160 et produit des mesures par format, la similarité CLIP, les résultats contre des contre-prompts et les écarts appariés face à la v1.

```bash
modal run --detach --profile ethancarollo software/modal_iris_training.py \
  --work "$run_work" --run-label iris-atlas-46k --benchmark-only \
  --previous-adapter software/.local/models/lfm3/adapter_model.safetensors
```

Le pilote de 6 800 images permet de comparer au run de novembre à nombre de mises à jour égal. Il sélectionne les familles et les tailles à tour de rôle et regroupe les dossiers suffixés `_partN` pour appliquer le plafond à toute la série.

```bash
pilot_work=software/.local/training/iris-atlas-46k-pilot
uv run --project software --group experiment --python 3.13 \
  python software/iris_experiment.py pilot "$pilot_work" \
  --source-work "$run_work" --images 6800
```

Pour entraîner puis évaluer ce pilote, utilise les commandes ci-dessus avec `--work "$pilot_work" --run-label iris-atlas-46k-pilot`. Le nombre d’étapes par défaut correspond au nombre d’images du manifeste.

Pour la revue visuelle, compare les sorties à taille native puis avec un zoom nearest neighbor. Note à l’aveugle la silhouette à 1×, la régularité des contours, les couleurs parasites, le respect de la vue et la possibilité d’intégrer le sprite dans un jeu. Pour les tuiles destinées à se répéter, vérifie aussi les raccords sur une grille. Compare chaque famille séparément. Si la v2 régresse sur les catégories rares, il faut enrichir ces catégories avec des packs propres et légendés avant de relancer. CLIP mesure l’accord avec la demande et sert de complément à cette revue.

Après revue, utilise `--publish-only --repo-id <compte>/<nouveau-depot-prive>` avec le même `--work` et `--run-label` pour publier le checkpoint et le rapport sélectionnés.
