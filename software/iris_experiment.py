"""Train an Iris LoRA on cached Atlas sprites and compare paired MCP generations."""

import argparse
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque

import yaml
from dotenv import dotenv_values
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebook"
CLIP_DIR = NOTEBOOKS / "evaluating/clip_score"
EXCLUDED_COLLECTIONS = {"flare_empyrean", "donkey_kong_country", "donkey_kong_country_2",
                        "donkey_kong_country_3"}
NON_PIXEL_ASSETS = re.compile(
    r"\b(?:low[- ]poly|3[- ]?d (?:render|model)|rendered 3d|photorealistic|screenshot|"
    r"wii shop|banner with (?:white |black |yellow )?text|no discernible (?:subject|objects?))\b",
    re.I,
)
TERRAIN_CAPTION = re.compile(r"\b(?:terrain|cobblestones?|ground tile|water tile|grass tile|dirt tile)\b", re.I)
EFFECT_CAPTION = re.compile(
    r"^(?:an? |the )?(?:pixel (?:art|ated) )?(?:(?:fiery |bright |golden |red |blue |stylized ))?"
    r"(?:spell effect|particle effect|visual effect|explosion|burst of|flash of|puff of smoke|"
    r"flame (?:shape|sprite)|diagonal slash|swirling ring of .* flames)\b", re.I)
SCREEN_CAPTION = re.compile(r"\b(?:title screen|game logo|splash screen|"
                            r"screen (?:displaying|showing)|color palette chart|sprite sheet)\b", re.I)
INTERFACE_CAPTION = re.compile(r"\b(?:hud icon|health bar|mana bar|inventory slot|interface button)\b", re.I)
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
for directory in (NOTEBOOKS / "dataset", NOTEBOOKS / "training", CLIP_DIR):
    sys.path.insert(0, str(directory))


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pixel_digest(canvas):
    return hashlib.sha256(f"{canvas.size}:".encode() + canvas.tobytes()).digest()


def source_collection(path):
    parts = path.split("/")
    return "/".join(parts[1:3]) if parts[1] == "external" else parts[1]


def describe_pairs(pairs):
    return {
        "pairs": pairs,
        "asset_families": dict(Counter(row["asset_family"] for row in pairs)),
        "collections": dict(Counter(source_collection(row["source"]) for row in pairs)),
        "canvas_sizes": dict(Counter("x".join(map(str, row["canvas_size"])) for row in pairs)),
        "review_status_counts": dict(Counter(row.get("review_status") or "unknown" for row in pairs)),
        "rights_status_counts": dict(Counter(row.get("rights_status") or "unknown" for row in pairs)),
    }


def prepare(work, atlas_path, limit, max_side, *, curated=False):
    from atlas_dataset import AtlasDataset
    from lfm3_training import load_annotations, training_caption

    atlas = AtlasDataset(ROOT, checkout=atlas_path, refresh=False)
    annotations, checkpoints = load_annotations(atlas)
    rng = random.Random(42)
    rng.shuffle(annotations)
    pairs = work / "train"
    if pairs.exists() and any(pairs.iterdir()):
        raise FileExistsError(f"{pairs} contient déjà des fichiers; choisis un nouveau dossier de travail.")
    pairs.mkdir(parents=True, exist_ok=True)
    hashes = set()
    collections = Counter()
    candidates = []
    characters = {
        "human_like", "anthropomorphic", "humanoid_robotic", "humanoid_unspecified",
    }
    creatures = {
        "animal_like", "insect_like", "arachnid_like", "serpentine", "aquatic_like",
        "amorphous", "plant_like", "mechanical_non_humanoid", "non_humanoid_unspecified",
        "animate_unspecified",
    }
    asset_families = {"background": "environment", "tile_set": "tile",
                      "interface_element": "interface", "font_glyph": "interface"}
    subject_families = dict.fromkeys(characters, "character") | dict.fromkeys(creatures, "creature") | {
        "object": "object", "weapon": "object", "armor": "object", "projectile": "object",
        "environment": "environment", "effect": "effect", "interface": "interface",
        "typography": "interface",
    }
    strata = defaultdict(deque)
    for row in annotations:
        source = row["source"]["dataset_path"]
        labels = row["labels"]
        width, height = row["annotated_size"]
        caption = row["caption_candidate"] or ""
        if (not source.startswith("data/") or NON_PIXEL_ASSETS.search(caption)
                or (curated and SCREEN_CAPTION.search(caption))):
            continue
        collection = source_collection(source)
        if collection in EXCLUDED_COLLECTIONS or re.search(r"(?:^|[-_/])mask(?:[-_.\/]|$)", source, re.I):
            continue
        asset = labels.get("asset_type")
        family = asset_families.get(asset)
        if asset == "single_sprite":
            family = subject_families.get(labels.get("subject_type"))
        if asset in {"single_sprite", "background"} and collection.startswith("kenney") and TERRAIN_CAPTION.search(caption):
            family = "tile"
        if asset == "single_sprite" and EFFECT_CAPTION.search(caption):
            family = "effect"
        if asset == "single_sprite" and INTERFACE_CAPTION.search(caption):
            family = "interface"
        if (not width or not height or max(width, height) > max_side
                or not family or labels.get("render_family") != "pixel_art"
                or labels.get("visual_quality") != "clean" or row["need_rework"] is not False
                or (asset == "single_sprite" and family not in {"environment", "tile"}
                    and labels.get("background_type") not in {"transparent", "solid_color"})
                or not caption.strip()):
            continue
        size_band = next(bound for bound in (48, 96, 160, 256, float("inf"))
                         if max(width, height) <= bound)
        strata[family, size_band].append((row, collection))
    candidate_count = sum(map(len, strata.values()))

    collection_cap = max(1, limit // (6 if curated else 4))
    active = deque(sorted(strata))
    tried = set()
    manifest = []
    pixel_hashes = set()

    def select_batch(count):
        selected = []
        while active and len(selected) < count:
            key = active.popleft()
            candidates = strata[key]
            while candidates:
                row, collection = candidates.popleft()
                digest = row.get("source_image_sha256")
                if collections[collection] >= collection_cap or not digest or digest in tried:
                    continue
                tried.add(digest)
                collections[collection] += 1
                selected.append((row, key[0], collection))
                break
            if candidates:
                active.append(key)

        return selected

    print(f"{candidate_count:,} candidates from Atlas {atlas.revision[:12]}", flush=True)
    while active and len(manifest) < limit:
        remaining = limit - len(manifest)
        selected = select_batch(min(4096, remaining) if curated else remaining)
        names = [row["source"]["dataset_path"] for row, _, _ in selected]
        hydrated = atlas.hydrate(names, allow_missing=True, checkout_filter=curated)
        for row, family, collection in selected:
            source = row["source"]["dataset_path"]
            labels = row["labels"]
            caption = row["caption_candidate"] or ""
            path = hydrated.get(source)
            if path is None:
                collections[collection] -= 1
                continue
            digest = row["source_image_sha256"]
            with path.open("rb") as stream:
                if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                    collections[collection] -= 1
                    continue
                stream.seek(0)
                if digest in hashes or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    collections[collection] -= 1
                    continue
            with Image.open(path) as original:
                if max(original.size) > max_side:
                    collections[collection] -= 1
                    continue
                sprite = original.convert("RGBA")
            canvas_size = tuple(((size + 15) // 16) * 16 for size in sprite.size)
            has_alpha = sprite.getchannel("A").getextrema()[0] < 255
            corners = [sprite.getpixel((x, y)) for x in (0, sprite.width - 1)
                       for y in (0, sprite.height - 1)]
            matte = corners[0] if not has_alpha and len(set(corners)) == 1 else "white"
            canvas = Image.new("RGBA", canvas_size, matte)
            canvas.alpha_composite(sprite, ((canvas.width - sprite.width) // 2, (canvas.height - sprite.height) // 2))
            canvas = canvas.convert("RGB")
            if curated:
                if all(low == high for low, high in canvas.getextrema()):
                    collections[collection] -= 1
                    continue
                pixel_hash = pixel_digest(canvas)
                if pixel_hash in pixel_hashes:
                    collections[collection] -= 1
                    continue
                pixel_hashes.add(pixel_hash)
            name = pairs / digest
            canvas.save(name.with_suffix(".png"))
            text = training_caption(caption, labels, canvas_size, mode="caption_only",
                                    composited_alpha=has_alpha)
            name.with_suffix(".txt").write_text(text, encoding="utf-8")
            hashes.add(digest)
            manifest.append({"asset_id": row["asset_id"], "source": source, "image_sha256": digest,
                             "checkpoint": row["annotation_checkpoint"], "caption": text, "asset_family": family,
                             "annotated_size": row["annotated_size"], "canvas_size": list(canvas_size),
                             "review_status": row.get("review_status"),
                             "rights_status": row.get("rights_status"),
                             "labels": row["labels"]})
        print(f"{len(manifest):,}/{limit:,} sprites prepared", flush=True)
        if not curated:
            break
    if len(manifest) < 32:
        raise RuntimeError(f"Only {len(manifest)} eligible images in the Atlas cache. Hydrate more sprites first.")
    if len(manifest) < limit and curated:
        print(f"Atlas quality filters retained {len(manifest):,} of {limit:,} requested sprites.", flush=True)
    atlas._check_revision()
    rights = Counter(row.get("rights_status") or "unknown" for row in manifest)
    reviews = Counter(row.get("review_status") or "unknown" for row in manifest)
    canvas_sizes = Counter("x".join(map(str, row["canvas_size"])) for row in manifest)
    json_file(work / "dataset.json", {"atlas_revision": atlas.revision, "checkpoints": checkpoints,
                                     "candidate_count": candidate_count, "collection_cap": collection_cap,
                                     "excluded_collections": sorted(EXCLUDED_COLLECTIONS),
                                     "max_side": max_side, "seed": 42, "review_status_counts": dict(reviews),
                                     "target_images": limit, "curated": curated,
                                     "rights_status_counts": dict(rights),
                                     "collections": dict(+collections), "canvas_sizes": dict(canvas_sizes),
                                     "asset_families": dict(Counter(row["asset_family"] for row in manifest)),
                                     "pairs": manifest})
    print(f"{len(manifest)} Atlas sprites prepared · {dict(collections)} · rights {dict(rights)}", flush=True)


def supplement_assets(work, source_work, atlas_path, *, curated=False):
    """Add named game asset packs from the same Atlas tree."""
    from atlas_dataset import AtlasDataset

    meta = json.loads((source_work / "dataset.json").read_text())
    atlas = AtlasDataset(ROOT, checkout=atlas_path, refresh=False)
    if atlas.revision != meta["atlas_revision"]:
        raise ValueError("Les assets complémentaires doivent provenir de la même révision Atlas.")
    if (work / "train").exists():
        raise FileExistsError(f"Choisis un nouveau dossier pour les assets complémentaires : {work}")
    train = work / "train"
    train.mkdir(parents=True)
    packs = [
        ("data/kenney/desert-shooter-pack/PNG/Interface/Tiles", "interface", 95,
         "Pixel art game interface element."),
        ("data/kenney/input-prompts-pixel/Tiles", "interface", 40,
         "Pixel art game control prompt icon."),
        ("data/kenney/pixel-platformer-blocks/Tiles", "tile", 145,
         "Pixel art terrain block tile."),
        ("data/kenney/pixel-platformer/Tiles/Backgrounds", "environment", 24,
         "Pixel art platform game background element."),
        ("data/ninja_adventure/content/particle", "effect", 5,
         "Pixel art environmental particle sprite."),
    ]
    if curated:
        packs.extend([
            ("data/kenney/cursor-pixel-pack/Tiles", "interface", 180,
             "Pixel art cursor icon on a plain white background."),
            ("data/kenney/tiny-town/Tiles", "tile", 132,
             "Small top-down pixel art town tile."),
            ("data/kenney/tiny-dungeon/Tiles", "tile", 132,
             "Small top-down pixel art dungeon tile."),
            ("data/kenney/desert-shooter-pack/PNG/Tiles/Tiles", "tile", 226,
             "Top-down pixel art desert terrain tile."),
        ])
    rng = random.Random(42)
    seen = {row["image_sha256"] for row in meta["pairs"]}
    seen_pixels = set()
    if curated:
        for digest in seen:
            with Image.open(source_work / "train" / f"{digest}.png") as image:
                seen_pixels.add(pixel_digest(image.convert("RGB")))
    supplemental = []
    for directory, family, limit, caption in packs:
        candidates = [name for name in atlas.paths(directory) if name.endswith(".png")]
        candidates.sort()
        rng.shuffle(candidates)
        for name, path in atlas.hydrate(candidates[:limit * 2], allow_missing=True,
                                       checkout_filter=curated).items():
            if sum(row["pack"] == directory for row in supplemental) >= limit:
                break
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest in seen:
                continue
            with Image.open(path) as image:
                sprite = image.convert("RGBA")
            if max(sprite.size) > meta["max_side"] or sprite.getchannel("A").getbbox() is None:
                continue
            size = tuple(((side + 15) // 16) * 16 for side in sprite.size)
            if len(sprite.getcolors(2) or []) == 1:
                continue
            canvas = Image.new("RGBA", size, "white")
            canvas.alpha_composite(sprite, ((size[0] - sprite.width) // 2, (size[1] - sprite.height) // 2))
            canvas = canvas.convert("RGB")
            if canvas.getextrema() == ((255, 255),) * 3:
                continue
            if curated:
                pixel_hash = pixel_digest(canvas)
                if all(low == high for low, high in canvas.getextrema()) or pixel_hash in seen_pixels:
                    continue
                seen_pixels.add(pixel_hash)
            text = caption
            if "pixel-platformer-blocks" in directory and family == "tile":
                material = Path(name).parent.name.lower()
                text = f"Pixel art {material} terrain block tile."
            if "/particle/" in name:
                material = path.stem.removeprefix("particle_").replace("_", " ")
                text = f"Pixel art {material} particle sprite."
            canvas.save(train / f"{digest}.png")
            (train / f"{digest}.txt").write_text(text, encoding="utf-8")
            seen.add(digest)
            supplemental.append({
                "asset_id": f"atlas-pack:{digest}", "source": name, "image_sha256": digest,
                "checkpoint": None, "caption": text, "asset_family": family, "pack": directory,
                "annotated_size": list(sprite.size), "canvas_size": list(size),
                "review_status": "atlas_pack_selection", "rights_status": "unknown",
                "labels": {"render_family": "pixel_art"},
            })
    target = meta.get("target_images", len(meta["pairs"])) if curated else len(meta["pairs"])
    keep = min(len(meta["pairs"]), target - len(supplemental))
    if keep < 32:
        raise ValueError("Le corpus LFM3 doit fournir au moins 32 images.")
    retained = [row for row in meta["pairs"] if not SCREEN_CAPTION.search(row["caption"])][:keep]
    for row in retained:
        if EFFECT_CAPTION.search(row["caption"]):
            row["asset_family"] = "effect"
    for row in retained:
        for extension in ("png", "txt"):
            filename = f'{row["image_sha256"]}.{extension}'
            shutil.copyfile(source_work / "train" / filename, train / filename)
    pairs = retained + supplemental
    meta.update(describe_pairs(pairs), supplemental_assets=len(supplemental))
    atlas._check_revision()
    json_file(work / "dataset.json", meta)
    print(f"{len(pairs)} images dont {len(supplemental)} compléments Atlas · {meta['asset_families']}", flush=True)


def prepare_pilot(work, source_work, limit):
    """Make an equal-step pilot from the prepared corpus, with a cap per series."""
    meta = json.loads((source_work / "dataset.json").read_text(encoding="utf-8"))
    rows = list(meta["pairs"])
    random.Random(42).shuffle(rows)
    buckets = defaultdict(deque)
    for row in rows:
        largest_side = max(row["canvas_size"])
        band = next((bound for bound in (48, 96, 160, 256) if largest_side <= bound), largest_side)
        buckets[row["asset_family"], band].append(row)

    active = deque(sorted(buckets))
    selected = []
    counts = Counter()
    cap = max(1, limit // 6)
    while active and len(selected) < limit:
        key = active.popleft()
        queue = buckets[key]
        while queue:
            row = queue.popleft()
            series = re.sub(r"_part\d+$", "", source_collection(row["source"]))
            if counts[series] < cap:
                counts[series] += 1
                selected.append(row)
                break
        if queue:
            active.append(key)

    if len(selected) != limit:
        raise ValueError(f"Sélection pilote insuffisante : {len(selected):,}/{limit:,} sprites.")
    train = work / "train"
    train.mkdir(parents=True)
    for row in selected:
        for extension in ("png", "txt"):
            filename = f'{row["image_sha256"]}.{extension}'
            shutil.copyfile(source_work / "train" / filename, train / filename)
    meta.update(describe_pairs(selected), target_images=limit, series_cap=cap,
                series_counts=dict(counts), source_images=len(rows),
                supplemental_assets=sum("pack" in row for row in selected))
    json_file(work / "dataset.json", meta)
    print(f"{len(selected):,} sprites dans le pilote · {meta['asset_families']}", flush=True)


def engine_interpreter():
    from iris_mcp import config_path

    default = DATA_HOME / "iris-pixelart/ai-toolkit"
    toolkit = config_path("IRIS_AI_TOOLKIT_DIR", default)
    return toolkit, config_path("IRIS_ENGINE_PYTHON", toolkit / "venv/bin/python")


def train(work, steps):
    from iris_mcp import model_config

    stage = DATA_HOME / "iris-pixelart/training-models" / hashlib.sha256(os.fsencode(work)).hexdigest()[:16]
    stage.parent.mkdir(parents=True, exist_ok=True)
    model = model_config(stage)
    model.pop("loras", None)
    model.pop("lora_mode", None)
    model["layer_offloading"] = False
    dataset = json.loads((work / "dataset.json").read_text(encoding="utf-8"))
    max_prepared_side = max(max(row["canvas_size"]) for row in dataset["pairs"])
    config = {
        "job": "extension", "config": {"name": "iris-lfm3-pilot", "process": [{
            "type": "sd_trainer", "device": "cuda:0", "training_folder": str(work / "weights"),
            "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
            "save": {"dtype": "bf16", "save_every": max(1, min(1000, steps // 20)),
                     "max_step_saves_to_keep": 2, "push_to_hub": False},
            "datasets": [{"folder_path": str(work / "train"), "caption_ext": "txt", "resolution": [max_prepared_side],
                          "bucket_tolerance": 16, "square_crop": False, "random_crop": False,
                          "cache_text_embeddings": False,
                          "cache_latents_to_disk": False}],
            "train": {"batch_size": 1, "steps": steps, "gradient_checkpointing": True,
                      "train_unet": True, "train_text_encoder": False, "cache_text_embeddings": False,
                      "noise_scheduler": "flowmatch", "timestep_type": "shift", "optimizer": "adamw8bit",
                      "lr": 5e-5, "dtype": "bf16", "disable_sampling": True, "seed": 42},
            "model": model,
        }]},
    }
    config_path = work / "training.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    toolkit, python = engine_interpreter()
    with (work / "training.log").open("wb") as log:
        completed = subprocess.run(
            [str(python), "-u", str(toolkit / "run.py"), str(config_path)], cwd=toolkit,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            stdout=log, stderr=subprocess.STDOUT,
        )
    checkpoint = work / "weights/iris-lfm3-pilot/iris-lfm3-pilot.safetensors"
    if completed.returncode or not checkpoint.is_file():
        raise RuntimeError(f"Training did not produce the final LoRA. See {work / 'training.log'}")
    return checkpoint


async def generate(work, model_id, lora, prompts, seeds):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=sys.executable, args=[str(ROOT / "software/iris_mcp.py")],
                                   env={**os.environ, "IRIS_LORA_PATH": str(lora) if lora else ""})
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for seed in seeds:
                for identifier, prompt in prompts.items():
                    target = work / "images" / model_id / identifier / f"seed_{seed}.png"
                    if target.is_file():
                        continue
                    result = await session.call_tool("generate_sprite", {
                        "prompt": prompt, "seed": seed, "width": 96, "height": 96, "steps": 12,
                    })
                    if result.isError:
                        raise RuntimeError(result.content[0].text)
                    data = base64.b64decode(result.content[1].data, validate=True)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    print(f"{model_id} · {identifier} · {seed}", flush=True)


def score(work, clip, prompts_path):
    from clip_evaluation import (compare_by_prompt, load_manifest, load_prompts,
                                 load_prompt_families, load_hard_negatives,
                                 save_csv, score_images)

    prompts = load_prompts(prompts_path)
    prompt_families = load_prompt_families(prompts_path)
    hard_negatives = load_hard_negatives(prompts_path)
    rows = load_manifest(work / "comparison.csv", prompts, "base")
    scores = score_images(rows, prompts, clip, hard_negatives=hard_negatives)
    summary = compare_by_prompt(scores, "base", prompt_groups=prompt_families)
    save_csv(work / "scores.csv", scores)
    save_csv(work / "summary.csv", summary)
    preview_seed = min({str(item["seed"]) for item in scores})
    by_pair = {(item["model_id"], item["prompt_id"], str(item["seed"])): item for item in scores}
    sheet = Image.new("RGB", (416, 36 + 224 * len(prompts)), "#F4F5F7")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "IRIS DE BASE", fill="#171A20")
    draw.text((220, 12), "IRIS + LORA", fill="#171A20")
    for index, identifier in enumerate(prompts):
        y = 36 + 224 * index
        for x, model in ((12, "base"), (220, "lora")):
            item = by_pair[model, identifier, preview_seed]
            with Image.open(item["image_path"]) as image:
                sheet.paste(image.convert("RGB").resize((192, 192), Image.Resampling.NEAREST), (x, y))
            draw.text((x, y + 197), f"{identifier} · seed {preview_seed} · CLIP {item['clip_similarity_0_100']:.1f}", fill="#171A20")
    sheet.save(work / "comparison.png")
    print(json.dumps(summary, indent=2))


def evaluate(work, lora, clip, seeds):
    from clip_evaluation import load_prompts, write_manifest_template

    catalog = load_prompts(CLIP_DIR / "prompts.jsonl")
    prompts = catalog
    prompt_file = work / "prompts.jsonl"
    environment = {**dotenv_values(ROOT / "software/.env"), **os.environ}
    settings = {"prompts": prompts, "seeds": list(seeds), "width": 96, "height": 96, "steps": 12,
                "guidance": 3.0, "lora": str(lora), "clip": str(clip),
                "offload": environment.get("IRIS_OFFLOAD", "1.0"),
                "iris_model": environment.get("IRIS_MODEL_DIR"),
                "text_encoder": environment.get("IRIS_TEXT_ENCODER_DIR")}
    with lora.open("rb") as stream:
        settings["lora_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    protocol = work / "evaluation.json"
    if protocol.exists() and json.loads(protocol.read_bytes()) != settings:
        raise ValueError("Evaluation settings differ from the existing run.")
    json_file(protocol, settings)
    prompt_file.write_text((CLIP_DIR / "prompts.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    manifest = work / "comparison.csv"
    if not manifest.exists():
        write_manifest_template(manifest, prompts, ["base", "lora"], seeds)
    for name, adapter in (("base", None), ("lora", lora)):
        asyncio.run(generate(work, name, adapter, prompts, seeds))
    _, python = engine_interpreter()
    subprocess.run([str(python), __file__, "score", str(work), "--clip", str(clip),
                    "--prompts-file", str(prompt_file)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "supplement", "pilot", "train", "evaluate", "score"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--atlas", type=Path, default=NOTEBOOKS / "dataset/atlas_work/sprite-pixelart-dataset")
    parser.add_argument("--clip", type=Path, default=DATA_HOME / "iris-pixelart/models/clip-vit-base-patch32")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--images", type=int, default=121434)
    parser.add_argument("--max-side", type=int, default=256)
    parser.add_argument("--curated", action="store_true", help="Écarte les planches et écrans, les images uniformes et les doublons de pixels.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--source-work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.mode == "prepare":
        work.mkdir(parents=True, exist_ok=True)
        prepare(work, args.atlas, args.images, args.max_side, curated=args.curated)
    elif args.mode == "supplement":
        if args.source_work is None:
            parser.error("supplement requiert --source-work.")
        supplement_assets(work, args.source_work.resolve(), args.atlas, curated=args.curated)
    elif args.mode == "pilot":
        if args.source_work is None:
            parser.error("pilot requiert --source-work.")
        prepare_pilot(work, args.source_work.resolve(), args.images)
    elif args.mode == "train":
        print(train(work, args.steps))
    elif args.mode == "evaluate":
        checkpoint = work / "weights/iris-lfm3-pilot/iris-lfm3-pilot.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        evaluate(work, checkpoint, args.clip, args.seeds)
    else:
        score(work, args.clip, args.prompts_file)


if __name__ == "__main__":
    main()
