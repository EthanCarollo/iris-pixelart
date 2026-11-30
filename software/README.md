# Iris‑3B via MCP

Le serveur expose l’outil `generate_sprite` à un client MCP par **stdio**. Il lance le moteur local d’AI Toolkit au premier appel, garde le modèle chargé pour les appels suivants et renvoie le PNG ainsi que son chemin. Iris‑3B génère directement en RGB. Le LoRA sprites est facultatif. [Intégration Iris‑3B dans AI Toolkit](https://github.com/ostris/ai-toolkit/tree/main/extensions_built_in/diffusion_models/iris3b)

## Installation

Sur Linux ou WSL 2 avec un GPU NVIDIA, CUDA et `uv`, lance depuis la racine du projet :

```bash
bash software/setup.sh --install-engine
```

AI Toolkit et son environnement CUDA sont installés dans `~/.local/share/iris-pixelart/ai-toolkit` par défaut. Sous WSL, cela évite de copier les bibliothèques CUDA vers le volume Windows.

Pour réutiliser un AI Toolkit déjà installé, lance `bash software/setup.sh` et renseigne `IRIS_AI_TOOLKIT_DIR` et `IRIS_ENGINE_PYTHON` dans `software/.env`. Le moteur doit disposer de l’extension Inference Engine et prendre en charge `iris3b`. [Documentation du moteur](https://github.com/ostris/ai-toolkit/tree/main/extensions_built_in/inference_engine)

Dans `software/.env`, renseigne :

- `IRIS_MODEL_DIR` avec le dossier qui contient `config.yaml` et `model.safetensors`.
- `IRIS_TEXT_ENCODER_DIR` avec le dossier local de Qwen3‑VL‑4B‑Instruct, ses poids safetensors, son `config.json` et son `tokenizer.json`. Si la variable est absente, le serveur utilise `text_encoder.pretrained` dans la configuration d’Iris et résout les chemins relatifs depuis le dossier du modèle.
- `IRIS_LORA_PATH` avec le chemin du fichier `.safetensors` si tu veux utiliser ton LoRA pixel art.

Sous WSL, utilise des chemins Linux, par exemple `/mnt/c/Models/iris-3b`. Les chemins relatifs partent de `software/`. Le moteur charge les poids depuis le disque en mode hors ligne. Le réglage `IRIS_OFFLOAD` vaut `1.0` par défaut et transfère les couches vers la RAM système pour limiter la VRAM.

### Récupérer les poids officiels

Si les poids ne sont pas déjà disponibles localement, récupère le checkpoint de base de [Sperid Labs](https://huggingface.co/speridlabs/iris-3b/tree/adc05b909fb05d4276d26aae5a52b36406b2ef26) et l’encodeur [Qwen3‑VL‑4B‑Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17). Les deux téléchargements représentent environ 21 Go.

```bash
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart"
hf_cli="$data_dir/ai-toolkit/venv/bin/hf"
"$hf_cli" download speridlabs/iris-3b config.yaml model.safetensors \
  --revision adc05b909fb05d4276d26aae5a52b36406b2ef26 --local-dir "$data_dir/models/iris-3b"
"$hf_cli" download Qwen/Qwen3-VL-4B-Instruct \
  --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir "$data_dir/models/qwen3-vl-4b" \
  --include '*.json' --include '*.jinja' --include '*.txt' --include 'model-*.safetensors'
```

Renseigne les deux dossiers obtenus dans `IRIS_MODEL_DIR` et `IRIS_TEXT_ENCODER_DIR`.

## Brancher un client

Sur Linux, configure le programme du serveur MCP avec `/chemin/vers/iris-pixelart/software/.local/mcp/bin/python` et passe le chemin absolu de `software/iris_mcp.py` en argument.

Pour un client Windows qui lance le serveur dans WSL :

```json
{
  "mcpServers": {
    "iris-pixelart": {
      "command": "wsl.exe",
      "args": [
        "-d", "Ubuntu", "--",
        "/mnt/c/Users/eth/Documents/GitHub/iris-pixelart/software/.local/mcp/bin/python",
        "/mnt/c/Users/eth/Documents/GitHub/iris-pixelart/software/iris_mcp.py"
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

### Imposer une palette

Ajoute `palette` à l’appel MCP avec 1 à 256 valeurs `#RRGGBB`. Voici un exemple avec un fond blanc et trois nuances pour le sprite.

```json
{
  "prompt": "A green frog mage holding a staff on a white background, pixel art sprite.",
  "palette": ["#FFFFFF", "#182D1A", "#52AC54", "#A2DF70"]
}
```

Le serveur ramène chaque pixel à une couleur autorisée, sans tramage. La même image RGB est renvoyée dans MCP et enregistrée sur disque. Les métadonnées `colors_used` indiquent les couleurs présentes. Une palette fixe les couleurs disponibles, et chaque image utilise celles dont elle a besoin. Inclure le blanc permet de conserver un fond blanc.

Pour vérifier la chaîne complète depuis la racine, génère un sprite de 96 × 96 en passant par MCP :

```bash
software/.local/mcp/bin/python software/smoke.py
```

Pour vérifier aussi la palette du PNG retourné, ajoute les couleurs au test.

```bash
software/.local/mcp/bin/python software/smoke.py \
  --color '#FFFFFF' --color '#182D1A' --color '#52AC54' --color '#A2DF70'
```
