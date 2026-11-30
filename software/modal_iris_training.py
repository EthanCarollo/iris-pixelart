"""Train, benchmark, and privately publish the 2026-11-30 Iris LoRA on Modal."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import modal


ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "iris-pixelart-lfm3-20261130"
DEFAULT_REPO_ID = "ethanzxv/Sharm-Iris-PixelArt-LFM3-20261130"
VOLUME_NAME = "iris-pixelart-lfm3-20261130"
VOLUME_PATH = Path("/iris")
AITK_COMMIT = "c3e949f7d761a927627975ec794c53ffeb0a9004"
IRIS_REPO = "speridlabs/iris-3b"
IRIS_REVISION = "adc05b909fb05d4276d26aae5a52b36406b2ef26"
TEXT_REPO = "Qwen/Qwen3-VL-4B-Instruct"
TEXT_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

HF_TOKEN = os.environ.get("HF_TOKEN")
HF_SECRET = (modal.Secret.from_dict({"HF_TOKEN": HF_TOKEN}) if HF_TOKEN
             else modal.Secret.from_name("huggingface"))
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

HF_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
TRAIN_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.13.0", "torchvision==0.28.0", "torchaudio==2.11.0",
        extra_options="--index-url https://download.pytorch.org/whl/cu130",
    )
    .run_commands(
        "git clone --filter=blob:none --no-checkout https://github.com/ostris/ai-toolkit.git /opt/ai-toolkit",
        f"git -C /opt/ai-toolkit fetch --depth=1 origin {AITK_COMMIT}",
        f"git -C /opt/ai-toolkit checkout --detach {AITK_COMMIT}",
        "git -C /opt/ai-toolkit submodule update --init --recursive",
        "python -m pip install --no-cache-dir -r /opt/ai-toolkit/requirements.txt",
    )
    .pip_install("mcp>=1.12,<2", "python-dotenv>=1,<2")
    .add_local_file(str(ROOT / "software/iris_mcp.py"), "/opt/iris/software/iris_mcp.py")
    .add_local_file(str(ROOT / "notebook/evaluating/clip_score/clip_evaluation.py"),
                    "/opt/iris/clip_evaluation.py")
    .add_local_file(str(ROOT / "notebook/evaluating/clip_score/prompts.jsonl"),
                    "/opt/iris/prompts.jsonl")
)

app = modal.App("iris-pixelart-lora-20261130")


@app.function(image=HF_IMAGE, secrets=[HF_SECRET], timeout=180)
def ensure_private_repo(repo_id: str):
    from huggingface_hub import HfApi, whoami

    token = os.environ["HF_TOKEN"]
    identity = whoami(token=token)
    if identity.get("name") != "ethanzxv":
        raise PermissionError(f"Le token HF authentifie {identity.get('name')!r}, attendu 'ethanzxv'.")
    api = HfApi(token=token)
    repo_url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model", token=token)
    if not info.private:
        api.update_repo_settings(repo_id=repo_id, repo_type="model", private=True)
        info = api.repo_info(repo_id=repo_id, repo_type="model", token=token)
    if not info.private:
        raise PermissionError("Le dépôt Hugging Face n'est pas privé.")
    return {"repo_id": repo_id, "private": bool(info.private), "url": str(repo_url)}


def _tail(path: Path, lines: int = 60) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _stream_command(command, *, cwd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"Commande terminée avec le code {code}. Dernier journal :\n{_tail(log_path)}")


def _download_models(root: Path):
    from huggingface_hub import snapshot_download

    models = root / "models"
    iris_dir = models / "iris-3b"
    text_dir = models / "qwen3-vl-4b"
    if not (iris_dir / "config.yaml").is_file() or not (iris_dir / "model.safetensors").is_file():
        snapshot_download(IRIS_REPO, revision=IRIS_REVISION,
                          allow_patterns=["config.yaml", "model.safetensors"],
                          local_dir=str(iris_dir), token=False)
    if not (text_dir / "config.json").is_file() or not any(text_dir.glob("*.safetensors")):
        snapshot_download(TEXT_REPO, revision=TEXT_REVISION,
                          allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"],
                          local_dir=str(text_dir), token=False)
    return iris_dir, text_dir


@app.function(image=HF_IMAGE, cpu=4, memory=16384, timeout=3600,
              volumes={str(VOLUME_PATH): VOLUME})
def cache_hf_assets():
    """Fetch public model assets on CPU so A100 time is reserved for train/eval."""
    from huggingface_hub import snapshot_download

    _download_models(VOLUME_PATH)
    clip_dir = VOLUME_PATH / "models" / "clip-vit-base-patch32"
    snapshot_download(CLIP_REPO, revision=CLIP_REVISION, local_dir=str(clip_dir), token=False,
                      allow_patterns=["*.json", "merges.txt", "model.safetensors", "pytorch_model.bin"])
    VOLUME.commit()
    return {"iris": str(VOLUME_PATH / "models/iris-3b"),
            "text_encoder": str(VOLUME_PATH / "models/qwen3-vl-4b"),
            "clip": str(clip_dir)}


def _training_config(run_root: Path, dataset: Path, steps: int, max_side: int, run_name: str,
                     iris_dir: Path, text_dir: Path):
    import yaml

    base_config = yaml.safe_load((iris_dir / "config.yaml").read_text(encoding="utf-8"))
    text_config = base_config.get("text_encoder") or {}
    text_config["pretrained"] = str(text_dir)
    base_config["text_encoder"] = text_config
    staged_model = run_root / "model-config"
    staged_model.mkdir(parents=True, exist_ok=True)
    (staged_model / "config.yaml").write_text(yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8")
    model_link = staged_model / "model.safetensors"
    if not model_link.exists():
        model_link.symlink_to(iris_dir / "model.safetensors")

    output = run_root / "output"
    config = {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [{
                "type": "sd_trainer",
                "training_folder": str(output),
                "device": "cuda:0",
                "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
                "save": {"dtype": "bf16", "save_every": 500,
                         "max_step_saves_to_keep": 3, "push_to_hub": False},
                "datasets": [{
                    "folder_path": str(dataset / "train"),
                    "caption_ext": "txt",
                    "caption_dropout_rate": 0.0,
                    "shuffle_tokens": False,
                    "cache_latents_to_disk": False,
                    # The Iris text embedding cache is 300 x (12 x 2560) BF16
                    # per caption; at this corpus size it would consume terabytes.
                    "cache_text_embeddings": False,
                    "resolution": [max_side],
                    "bucket_tolerance": 16,
                    "square_crop": False,
                    "random_crop": False,
                    "scale": 1.0,
                }],
                "train": {
                    "batch_size": 1,
                    "steps": steps,
                    "gradient_accumulation_steps": 1,
                    "train_unet": True,
                    "train_text_encoder": False,
                    "gradient_checkpointing": True,
                    "cache_text_embeddings": False,
                    "noise_scheduler": "flowmatch",
                    "timestep_type": "shift",
                    "optimizer": "adamw8bit",
                    "lr": 5e-5,
                    "dtype": "bf16",
                    "seed": 42,
                    "disable_sampling": True,
                },
                "model": {
                    "arch": "iris3b",
                    "name_or_path": str(staged_model),
                    "te_name_or_path": str(text_dir),
                    "dtype": "bf16",
                    "quantize": True,
                    "qtype": "qfloat8",
                    "quantize_te": True,
                    "qtype_te": "qfloat8",
                    "low_vram": True,
                    "layer_offloading": False,
                },
            }],
        },
    }
    path = run_root / "training.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


async def _generate_model_images(run_root: Path, model_id: str, lora: Path | None,
                                 prompts: dict, seeds: list[int], formats: dict,
                                 iris_dir: Path, text_dir: Path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"}}
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "IRIS_MODEL_DIR": str(iris_dir),
        "IRIS_TEXT_ENCODER_DIR": str(text_dir),
        "IRIS_LORA_PATH": str(lora) if lora else "",
        "IRIS_AI_TOOLKIT_DIR": "/opt/ai-toolkit",
        "IRIS_ENGINE_PYTHON": sys.executable,
        "IRIS_OFFLOAD": "0.0",
        "XDG_DATA_HOME": "/tmp/iris-data",
    })
    server = StdioServerParameters(command=sys.executable,
                                   args=["/opt/iris/software/iris_mcp.py"], env=env)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for width, height in formats:
                for seed in seeds:
                    for prompt_id in formats[width, height]:
                        prompt = prompts[prompt_id]
                        target = run_root / "benchmark" / "images" / model_id / prompt_id / f"seed_{seed}.png"
                        if target.is_file():
                            continue
                        result = await session.call_tool("generate_sprite", {
                            "prompt": prompt, "seed": seed, "width": width, "height": height,
                            "steps": 20, "guidance": 3.0,
                        })
                        if result.isError:
                            message = result.content[0].text if result.content else "Erreur MCP inconnue."
                            raise RuntimeError(f"{model_id}/{prompt_id}/{seed}: {message}")
                        image_part = next((item for item in result.content if getattr(item, "type", None) == "image"), None)
                        if image_part is None:
                            raise RuntimeError(f"Aucune image dans le résultat {model_id}/{prompt_id}/{seed}.")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(base64.b64decode(image_part.data, validate=True))
                        print(f"Benchmark {model_id} · {prompt_id} · seed {seed}", flush=True)


def _run_benchmark(run_root: Path, lora: Path, iris_dir: Path, text_dir: Path):
    from collections import Counter, defaultdict
    from PIL import Image, ImageDraw, ImageOps

    sys.path.insert(0, "/opt/iris")
    from clip_evaluation import (compare_by_prompt, load_hard_negatives, load_manifest,
                                 load_prompt_families, load_prompts, save_csv,
                                 score_images, write_manifest_template)

    source_path = Path("/opt/iris/prompts.jsonl")
    source_prompts = load_prompts(source_path)
    source_families = load_prompt_families(source_path)
    source_negatives = load_hard_negatives(source_path)
    selected = Counter()
    balanced_prompts = {}
    for key, prompt in source_prompts.items():
        family = source_families[key]
        if selected[family] < 3:
            balanced_prompts[key] = prompt
            selected[family] += 1
    source_prompts = balanced_prompts
    sizes, seeds = [(64, 64), (96, 96), (96, 160), (256, 160)], [42, 123]
    formats = defaultdict(list)
    prompts, families, negatives, originals = {}, {}, {}, {}
    for width, height in sizes:
        for prompt_id, prompt in source_prompts.items():
            expanded_id = f"{prompt_id}_{width}x{height}"
            formats[width, height].append(expanded_id)
            originals[expanded_id] = prompt_id
            prompts[expanded_id] = prompt
            families[expanded_id] = source_families[prompt_id]
            negatives[expanded_id] = source_negatives[prompt_id]

    benchmark = run_root / "benchmark"
    manifest = benchmark / "manifest.csv"
    # The formats can change between a failed and resumed evaluation. Rebuild
    # our generated manifest so it always matches the current prompt IDs.
    manifest.unlink(missing_ok=True)
    write_manifest_template(manifest, prompts, ["base", "lora"], seeds)
    for model_id, adapter in (("base", None), ("lora", lora)):
        asyncio.run(_generate_model_images(run_root, model_id, adapter, prompts, seeds,
                                           formats, iris_dir, text_dir))

    clip_dir = VOLUME_PATH / "models" / "clip-vit-base-patch32"
    if not (clip_dir / "config.json").is_file():
        raise FileNotFoundError("CLIP doit être mis en cache avant de réserver l'A100.")
    rows = load_manifest(manifest, prompts, "base")
    for row in rows:
        size = tuple(map(int, row["prompt_id"].rsplit("_", 1)[1].split("x")))
        with Image.open(row["image_path"]) as source:
            if source.size != size:
                raise ValueError(f"Dimensions reçues {source.size}, attendues {size}: {row['image_path']}")
    scores = score_images(rows, prompts, str(clip_dir), batch_size=8, device="cuda",
                          hard_negatives=negatives)
    for row in scores:
        row["clip_model_revision"] = CLIP_REVISION
    # Average across formats before resampling so each prompt is one unit.
    clusters = defaultdict(list)
    for row in scores:
        clusters[row["model_id"], originals[row["prompt_id"]], row["seed"]].append(row)
    metrics = ("clip_similarity_0_100", "hard_negative_win", "hard_negative_margin_0_100")
    aggregate = [
        {"model_id": model, "prompt_id": prompt, "seed": seed,
         **{metric: sum(float(row[metric]) for row in group) / len(group) for metric in metrics}}
        for (model, prompt, seed), group in clusters.items()
    ]
    summary = compare_by_prompt(aggregate, "base", prompt_groups=source_families,
                                bootstrap_samples=10000, random_seed=42)
    image_counts = Counter(row["model_id"] for row in scores)
    for row in summary:
        row["n_images"] = image_counts[row["model_id"]]
        row["bootstrap_unit"] = "prompt averaged across formats, then paired seed"
    by_format = []
    for (width, height), identifiers in formats.items():
        subset = [row for row in scores if row["prompt_id"] in identifiers]
        by_format.extend({"format": f"{width}x{height}", **row} for row in compare_by_prompt(
            subset, "base", prompt_groups=families, bootstrap_samples=10000, random_seed=42))
    save_csv(benchmark / "summary_by_format.csv", by_format)
    benchmark_root = benchmark.resolve()
    for row in scores:
        row["image_path"] = str(Path(row["image_path"]).resolve().relative_to(benchmark_root))
    save_csv(benchmark / "scores.csv", scores)
    save_csv(benchmark / "summary.csv", summary)

    grid = Image.new("RGB", (196 * len(sizes) * 2, 36 + 242 * len(source_prompts)), "#F4F5F7")
    draw = ImageDraw.Draw(grid)
    headers = [(model, f"{w}x{h}", f"{model} {w}x{h}")
               for w, h in sizes for model in ("base", "lora")]
    for model_id, size, title in headers:
        draw.text((12 + headers.index((model_id, size, title)) * 196, 12), title, fill="#171A20")
    by_key = {(row["model_id"], row["prompt_id"], str(row["seed"])): row for row in scores}
    identical_pairs = sum(
        row["image_sha256"] == by_key["base", row["prompt_id"], str(row["seed"])]["image_sha256"]
        for row in scores if row["model_id"] == "lora"
    )
    if identical_pairs == image_counts["lora"]:
        raise RuntimeError("Le benchmark n’a détecté aucun changement de PNG après chargement du LoRA.")
    for index, original_id in enumerate(source_prompts):
        y = 36 + 242 * index
        draw.text((12, y), original_id, fill="#171A20")
        for column, (model_id, size, _) in enumerate(headers):
            prompt_id = f"{original_id}_{size}"
            item = by_key[(model_id, prompt_id, "42")]
            path = benchmark / item["image_path"]
            with Image.open(path) as source:
                thumb = ImageOps.contain(source.convert("RGB"), (176, 176), Image.Resampling.NEAREST)
            x = 12 + column * 196
            grid.paste(thumb, (x + (176 - thumb.width) // 2, y + 18 + (176 - thumb.height) // 2))
            draw.text((x, y + 198), f"CLIP {item['clip_similarity_0_100']:.1f} · Δneg {item['hard_negative_margin_0_100']:.1f}",
                      fill="#171A20")
    grid.save(benchmark / "comparison.png")
    evaluation = {
        "clip_model": CLIP_REPO,
        "clip_revision": scores[0]["clip_model_revision"],
        "clip_model_config_sha256": scores[0]["clip_model_config_sha256"],
        "clip_processor_sha256": scores[0]["clip_processor_sha256"],
        "prompts_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "sizes": sizes,
        "seeds": seeds,
        "generation_steps": 20,
        "guidance": 3.0,
        "base_prompt_count": len(source_prompts),
        "baseline": "base",
        "bootstrap_samples": 10000,
        "bootstrap_seed": 42,
        "bootstrap_clusters": "original prompt, averaged across formats",
        "identical_pairs": identical_pairs,
        "image_counts": dict(image_counts),
        "metrics": ["100 * max(0, cosine)", "2.5 * max(0, cosine)",
                    "hard-negative accuracy", "hard-negative margin"],
        "previous_adapter_comparison": "Unavailable: the previous private repository contains no LoRA weight file.",
    }
    (benchmark / "evaluation.json").write_text(json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    return summary, evaluation


def _write_model_card(publish: Path, dataset_meta: dict, steps: int, benchmark_summary: list,
                      revision: str, run_name: str, prompt_count: int):
    best = next(row for row in benchmark_summary if row["model_id"] == "lora")
    base = next(row for row in benchmark_summary if row["model_id"] == "base")
    rights = ", ".join(f"{key}: {value}" for key, value in sorted(dataset_meta.get("rights_status_counts", {}).items()))
    reviews = ", ".join(f"{key}: {value}" for key, value in sorted(dataset_meta.get("review_status_counts", {}).items()))
    text = f'''---
base_model: {IRIS_REPO}
tags:
- iris3b
- lora
- pixel-art
- private-training
---
# Iris Pixel Art LoRA · 30 novembre 2026

LoRA rang 16, alpha 16, entraîné en BF16 sur Iris-3B avec AI Toolkit au commit `{AITK_COMMIT}`. Le run utilise {steps:,} mises à jour sur {len(dataset_meta.get('pairs', [])):,} sprites préparés; cela représente {steps / max(1, len(dataset_meta.get('pairs', []))):.3f} epoch équivalent en nombre d’images. Les sprites gardent leur résolution native, regroupés par buckets de 16 pixels jusqu’à 256×256. Le texte encodeur est gelé, et les deux modèles sont quantifiés QFloat8 pendant l’entraînement.

## Corpus

- Atlas revision: `{revision}`
- LFM3 checkpoints: `{json.dumps(dataset_meta.get('checkpoints', {}), ensure_ascii=False)}`
- Images utilisées: {len(dataset_meta.get('pairs', [])):,}
- Images complémentaires sélectionnées dans les packs Atlas à la même révision: {dataset_meta.get('supplemental_assets', 0)}
- Familles d’assets: `{json.dumps(dataset_meta.get('asset_families', {}), ensure_ascii=False)}`
- Dimensions de canevas distinctes: {len(dataset_meta.get('canvas_sizes', {}))}
- Collections écartées après revue: `{json.dumps(dataset_meta.get('excluded_collections', []), ensure_ascii=False)}`
- Répartition par collection: `{json.dumps(dataset_meta.get('collections', {}), ensure_ascii=False)}`
- Statuts de revue: {reviews}
- Statuts des droits déclarés: {rights}

La préparation filtre les annotations et les sources pour privilégier le pixel art. Le manifeste conserve les statuts de revue et de droits fournis par Atlas. La répartition ci-dessus indique les familles pour lesquelles le LoRA a reçu peu d’exemples. Ce dépôt est privé.

## Benchmark CLIP

Comparaison appariée avec Iris-3B de base sur {prompt_count} prompts, deux graines (42 et 123) et quatre formats (64×64, 96×96, 96×160, 256×160). Les résultats par format figurent dans `benchmark/summary_by_format.csv`. Similarité `/100` de {best['mean_clip_similarity_0_100']:.3f} pour le LoRA et {base['mean_clip_similarity_0_100']:.3f} pour Iris base. Différence LoRA-base {best['delta_vs_baseline']:+.3f} (IC bootstrap 95 % [{best['delta_ci_95_low']:+.3f}, {best['delta_ci_95_high']:+.3f}]). CLIPScore du LoRA {best['mean_clipscore_official']:.3f}. Taux de réussite contre les contre-prompts de {best.get('hard_negative_accuracy', float('nan')):.3f} et marge moyenne de {best.get('hard_negative_margin_0_100', float('nan')):.3f}.

Utilise `benchmark/comparison.png` pour examiner les silhouettes, la netteté, les artefacts et les détails à chaque format. Les CSV mesurent la correspondance entre les images et le texte avec CLIP.

## Utilisation

Télécharge `adapter_model.safetensors` et renseigne son chemin dans `IRIS_LORA_PATH` pour l’utiliser avec le serveur MCP Iris Pixel Art. Commence avec les formats du benchmark.

## Comparaison avec l’ancien LoRA

L’ancien dépôt Monster ne contient pas le fichier LoRA; seuls les PNG archivés sont disponibles. Ils ne permettent pas de générer le même test avec cet adapter. Le rapport précédent signale aussi des contrôles Iris base striés. Le benchmark fourni compare donc ce nouveau LoRA à Iris base, et non aux poids absents de l’ancien adapter.
'''
    (publish / "README.md").write_text(text, encoding="utf-8")


@app.function(
    image=TRAIN_IMAGE,
    gpu="A100-80GB",
    cpu=16,
    memory=65536,
    # Bound the complete A100 invocation (training plus benchmark) to four hours.
    timeout=14400,
    retries=0,
    single_use_containers=True,
    volumes={str(VOLUME_PATH): VOLUME},
    secrets=[HF_SECRET],
)
def train_benchmark_publish(run_name: str, archive_path: str, steps: int, repo_id: str,
                            train_only: bool = False, archive_hash: str = "",
                            benchmark_only: bool = False):
    import torch
    from huggingface_hub import HfApi

    started = time.monotonic()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Le GPU Modal attribué ne prend pas en charge BF16.")
    print(f"GPU: {torch.cuda.get_device_name(0)} · torch {torch.__version__} · BF16", flush=True)
    run_root = VOLUME_PATH / "runs" / run_name
    run_root.mkdir(parents=True, exist_ok=True)
    archive = VOLUME_PATH / archive_path.lstrip("/")
    dataset_dir = run_root / "dataset"
    provenance = run_root / "input.sha256"
    if benchmark_only:
        if not (dataset_dir / "dataset.json").is_file():
            raise FileNotFoundError(f"Jeu d’entraînement absent sur le volume Modal : {dataset_dir}")
    elif provenance.is_file() and provenance.read_text().strip() != archive_hash:
        raise ValueError("Le manifeste d’entrée ne correspond pas au checkpoint présent.")
    if not benchmark_only and not (dataset_dir / "dataset.json").is_file():
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:") as bundle:
            bundle.extractall(dataset_dir, filter="data")
        provenance.write_text(archive_hash + "\n")
    dataset_meta = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    expected = len(dataset_meta["pairs"])
    if steps < 1 or steps > expected:
        raise ValueError(f"Étapes demandées ({steps}) incompatibles avec le corpus ({expected}).")
    max_side = max(max(row["canvas_size"]) for row in dataset_meta["pairs"])
    iris_dir, text_dir = _download_models(VOLUME_PATH)
    if not (VOLUME_PATH / "models/clip-vit-base-patch32/config.json").is_file():
        raise FileNotFoundError("CLIP doit être mis en cache avant de réserver l'A100.")
    config_path = _training_config(run_root, dataset_dir, steps, max_side, run_name,
                                   iris_dir, text_dir)
    volume = VOLUME
    volume.commit()

    output_root = run_root / "output" / run_name
    lora = output_root / f"{run_name}.safetensors"
    env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"}}
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "DISABLE_TELEMETRY": "YES", "TOKENIZERS_PARALLELISM": "false"})
    completed_steps = run_root / "completed_steps.txt"
    if completed_steps.is_file() and completed_steps.read_text().strip() != str(steps):
        raise ValueError("Un checkpoint final existe déjà pour un autre nombre d’étapes.")
    if not (completed_steps.is_file() and lora.is_file()):
        _stream_command([sys.executable, "-u", "/opt/ai-toolkit/run.py", str(config_path)],
                        cwd="/opt/ai-toolkit", env=env, log_path=run_root / "training.log")
        if lora.is_file():
            completed_steps.write_text(f"{steps}\n")
    volume.commit()
    if not lora.is_file():
        numbered = sorted(output_root.glob(f"{run_name}_*.safetensors"))
        if not numbered:
            raise FileNotFoundError(f"LoRA final absent dans {output_root}; journal:\n{_tail(run_root / 'training.log')}")
        lora = numbered[-1]
    if train_only:
        return {"run_name": run_name, "steps": steps, "train_images": expected,
                "max_resolution": max_side, "lora_file": str(lora),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "training_log_tail": _tail(run_root / "training.log")}

    if benchmark_only:
        summary, evaluation = _run_benchmark(run_root, lora, iris_dir, text_dir)
        benchmark = run_root / "benchmark"
        publish = run_root / "publish"
        publish.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lora, publish / "adapter_model.safetensors")
        shutil.copy2(config_path, publish / "training.yaml")
        shutil.copy2(dataset_dir / "dataset.json", publish / "dataset.json")
        shutil.copy2(run_root / "training.log", publish / "training.log")
        shutil.copytree(benchmark, publish / "benchmark", dirs_exist_ok=True)
        revision = dataset_meta["atlas_revision"]
        _write_model_card(publish, dataset_meta, steps, summary, revision, run_name,
                          evaluation["base_prompt_count"])
        volume.commit()
        return {
            "run_name": run_name,
            "steps": steps,
            "train_images": expected,
            "max_resolution": max_side,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "benchmark_summary": summary,
            "evaluation": evaluation,
            "benchmark_path": str(benchmark),
            "lora_file": str(lora),
        }

    if "HF_TOKEN" not in os.environ:
        raise RuntimeError("HF_TOKEN absent du secret Modal; le LoRA reste dans le volume Modal.")
    api = HfApi(token=os.environ["HF_TOKEN"])
    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise PermissionError("Le dépôt HF doit être privé.")
    summary, evaluation = _run_benchmark(run_root, lora, iris_dir, text_dir)
    benchmark = run_root / "benchmark"
    publish = run_root / "publish"
    if publish.exists():
        shutil.rmtree(publish)
    publish.mkdir(parents=True)
    shutil.copy2(lora, publish / "adapter_model.safetensors")
    shutil.copy2(config_path, publish / "training.yaml")
    shutil.copy2(dataset_dir / "dataset.json", publish / "dataset.json")
    shutil.copy2(run_root / "training.log", publish / "training.log")
    shutil.copytree(benchmark, publish / "benchmark")
    revision = dataset_meta["atlas_revision"]
    _write_model_card(publish, dataset_meta, steps, summary, revision, run_name,
                      evaluation["base_prompt_count"])
    volume.commit()

    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise PermissionError("Le dépôt HF est devenu public; publication annulée.")
    uploaded = api.upload_folder(
        folder_path=str(publish),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Publish {run_name} BF16 LoRA and paired benchmark",
    )
    volume.commit()
    return {
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "private": True,
        "commit": str(uploaded.oid),
        "run_name": run_name,
        "atlas_revision": revision,
        "train_images": expected,
        "steps": steps,
        "max_resolution": max_side,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "lora_file": str(lora),
        "benchmark_summary": summary,
        "evaluation": evaluation,
    }


@app.function(image=HF_IMAGE, cpu=4, memory=8192, timeout=1800,
              volumes={str(VOLUME_PATH): VOLUME}, secrets=[HF_SECRET])
def publish_artifacts(run_name: str, repo_id: str):
    """Publish the already-prepared adapter and benchmark without renting a GPU."""
    # A 403 from the Xet write-token endpoint can mask the Hub's upload error;
    # use the Hub's documented non-Xet transfer path for this small artifact set.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi

    publish = VOLUME_PATH / "runs" / run_name / "publish"
    adapter = publish / "adapter_model.safetensors"
    report = publish / "benchmark" / "summary.csv"
    if not adapter.is_file() or not report.is_file():
        raise FileNotFoundError(f"Checkpoint ou benchmark manquant dans {publish}.")
    api = HfApi(token=os.environ["HF_TOKEN"])
    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise PermissionError("Le dépôt HF doit être privé.")
    uploaded = api.upload_folder(
        folder_path=str(publish),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Publish {run_name} BF16 LoRA and paired benchmark",
    )
    return {
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "private": True,
        "commit": str(uploaded.oid),
        "run_name": run_name,
    }


@app.local_entrypoint()
def main(work: str, steps: int = 0, repo_id: str = DEFAULT_REPO_ID,
         train_only: bool = False, gpu_timeout: int = 0, enqueue: bool = False,
         benchmark_only: bool = False, publish_only: bool = False):
    work_dir = Path(work).expanduser().resolve()
    dataset_json = work_dir / "dataset.json"
    if not dataset_json.is_file() or not (work_dir / "train").is_dir():
        raise FileNotFoundError("Le dossier work doit contenir dataset.json et train/.")
    metadata = json.loads(dataset_json.read_text(encoding="utf-8"))
    image_count = len(metadata.get("pairs", []))
    if image_count < 32:
        raise ValueError(f"Corpus trop petit : {image_count} images.")
    if benchmark_only and publish_only:
        raise ValueError("Choisis benchmark_only ou publish_only, pas les deux.")
    if publish_only:
        dataset_hash = hashlib.sha256(dataset_json.read_bytes()).hexdigest()[:12]
        remote_run_name = f"{RUN_NAME}-{dataset_hash}"
        result = publish_artifacts.remote(remote_run_name, repo_id)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return
    if steps == 0:
        steps = image_count
    if not 1 <= steps <= image_count:
        raise ValueError(f"steps doit être entre 1 et {image_count}.")
    archive_hash = ""
    if benchmark_only:
        archive = None
        print(f"Reprise du benchmark · checkpoint conservé sur Modal · étapes: {steps:,}", flush=True)
    else:
        archive = work_dir / "modal-input.tar"
        with tarfile.open(archive, "w") as bundle:
            bundle.add(work_dir / "train", arcname="train")
            bundle.add(dataset_json, arcname="dataset.json")
        with archive.open("rb") as source:
            archive_hash = hashlib.file_digest(source, "sha256").hexdigest()
        print(f"Corpus: {image_count:,} sprites · étapes: {steps:,} · SHA256 tar: {archive_hash}", flush=True)
        assets = cache_hf_assets.remote()
        print(f"Modèles en cache: {json.dumps(assets, ensure_ascii=False)}", flush=True)
    if not benchmark_only:
        repo = ensure_private_repo.remote(repo_id)
        if not repo["private"]:
            raise PermissionError("Le dépôt Hugging Face n'est pas privé.")
    max_timeout = 3600 if benchmark_only else 1200 if train_only else 14400
    timeout = gpu_timeout or max_timeout
    if not 1 <= timeout <= max_timeout:
        raise ValueError(f"gpu_timeout doit être entre 1 et {max_timeout} secondes.")
    dataset_hash = hashlib.sha256(dataset_json.read_bytes()).hexdigest()[:12]
    suffix = "calibration" if train_only else dataset_hash
    remote_run_name = f"{RUN_NAME}-{suffix}"
    remote_archive = f"/inputs/{remote_run_name}.tar"
    if not benchmark_only:
        with VOLUME.batch_upload(force=True) as batch:
            batch.put_file(str(archive), remote_archive)
    worker = train_benchmark_publish.with_options(
        timeout=timeout,
        gpu="L40S" if benchmark_only else "A100-80GB",
    )
    args = remote_run_name, remote_archive, steps, repo_id, train_only, archive_hash, benchmark_only
    if enqueue:
        call = worker.spawn(*args)
        (work_dir / "modal-call-id.txt").write_text(f"{call.object_id}\n", encoding="utf-8")
        print(f"Run Modal soumis : {call.object_id}", flush=True)
        return
    result = worker.remote(*args)
    (work_dir / "modal-result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
