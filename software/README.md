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

`software/modal_iris_training.py` installe AI Toolkit au commit épinglé, entraîne en BF16 sur A100-80GB et sauvegarde le checkpoint sur un volume Modal. Il compare Iris base au LoRA en 48×48, 96×96, 96×160 et 256×160, puis publie l’adapter et ses rapports dans le dépôt privé `ethanzxv/Sharm-Iris-PixelArt-LFM3-20261130`. Le token Hugging Face doit être disponible sous `HF_TOKEN` dans le shell. Modal le reçoit via un secret éphémère.

Un passage de calibration de 100 étapes, sans benchmark ni publication, peut mesurer le débit avant le run complet :

```bash
HF_TOKEN="$HF_TOKEN" modal run --profile ethancarollo software/modal_iris_training.py \
  --work software/.local/training/iris-lfm3-20261130-multires \
  --steps 100 --train-only
```

Pour le run final, prépare un sous-ensemble Atlas adapté au débit mesuré et renseigne `--steps` et `--gpu-timeout` en réservant du temps au benchmark. Un passage sur ce sous-ensemble couvre seulement une partie du corpus Atlas. Le calcul des embeddings texte se fait à la volée pour limiter le stockage.
