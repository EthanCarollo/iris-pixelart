"""Train an Iris LoRA on cached Atlas sprites and compare paired MCP generations."""

import argparse
import asyncio
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import yaml
from dotenv import dotenv_values
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebook"
CLIP_DIR = NOTEBOOKS / "evaluating/clip_score"
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
for directory in (NOTEBOOKS / "dataset", NOTEBOOKS / "training", CLIP_DIR):
    sys.path.insert(0, str(directory))


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(work, atlas_path, limit):
    from atlas_dataset import AtlasDataset
    from lfm3_training import load_annotations, training_caption

    atlas = AtlasDataset(ROOT, checkout=atlas_path, refresh=False)
    annotations, checkpoints = load_annotations(atlas)
    rng = random.Random(42)
    rng.shuffle(annotations)
    pairs = work / "train"
    pairs.mkdir()
    hashes = set()
    collections = Counter()
    manifest = []
    for row in annotations:
        source = row["source"]["dataset_path"]
        labels = row["labels"]
        width, height = row["annotated_size"]
        caption = row["caption_candidate"] or ""
        if (not source.startswith("data/") or not width or not height or max(width, height) > 96
                or labels.get("asset_type") != "single_sprite" or labels.get("render_family") != "pixel_art"
                or labels.get("visual_quality") != "clean" or row["need_rework"] is not False
                or not caption.strip()):
            continue
        parts = source.split("/")
        collection = "/".join(parts[1:3]) if parts[1] == "external" else parts[1]
        if collections[collection] >= max(1, limit // 4):
            continue
        path = atlas.path(source)
        if not path.is_file():
            continue
        digest = row["source_image_sha256"]
        with path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                continue
            stream.seek(0)
            if digest in hashes or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                continue
        with Image.open(path) as original:
            if max(original.size) > 96:
                continue
            sprite = original.convert("RGBA")
        canvas = Image.new("RGBA", (96, 96), "white")
        canvas.alpha_composite(sprite, ((96 - sprite.width) // 2, (96 - sprite.height) // 2))
        name = pairs / row["asset_id"]
        canvas.convert("RGB").save(name.with_suffix(".png"))
        text = training_caption(caption, labels, (96, 96), mode="caption_only",
                                composited_alpha=sprite.getchannel("A").getextrema()[0] < 255)
        name.with_suffix(".txt").write_text(text, encoding="utf-8")
        hashes.add(digest)
        collections[collection] += 1
        manifest.append({"asset_id": row["asset_id"], "source": source, "image_sha256": digest,
                         "checkpoint": row["annotation_checkpoint"], "caption": text})
        if len(manifest) == limit:
            break
    if len(manifest) < 32:
        raise RuntimeError(f"Only {len(manifest)} eligible images in the Atlas cache. Hydrate more sprites first.")
    atlas._check_revision()
    json_file(work / "dataset.json", {"atlas_revision": atlas.revision, "checkpoints": checkpoints,
                                     "collections": dict(collections), "pairs": manifest})
    print(f"{len(manifest)} Atlas sprites prepared · {dict(collections)}", flush=True)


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
    config = {
        "job": "extension", "config": {"name": "iris-lfm3-pilot", "process": [{
            "type": "sd_trainer", "device": "cuda:0", "training_folder": str(work / "weights"),
            "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
            "save": {"dtype": "float16", "save_every": max(1, steps // 2),
                     "max_step_saves_to_keep": 2, "push_to_hub": False},
            "datasets": [{"folder_path": str(work / "train"), "caption_ext": "txt", "resolution": [96],
                          "square_crop": False, "random_crop": False, "cache_text_embeddings": True,
                          "cache_latents_to_disk": False}],
            "train": {"batch_size": 1, "steps": steps, "gradient_checkpointing": True,
                      "train_unet": True, "train_text_encoder": False, "cache_text_embeddings": True,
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


async def generate(work, model_id, lora, prompts, seed):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=sys.executable, args=[str(ROOT / "software/iris_mcp.py")],
                                   env={**os.environ, "IRIS_LORA_PATH": str(lora) if lora else ""})
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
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
    from clip_evaluation import compare_by_prompt, load_manifest, load_prompts, save_csv, score_images

    prompts = load_prompts(prompts_path)
    rows = load_manifest(work / "comparison.csv", prompts, "base")
    scores = score_images(rows, prompts, clip)
    summary = compare_by_prompt(scores, "base")
    save_csv(work / "scores.csv", scores)
    save_csv(work / "summary.csv", summary)
    by_pair = {(item["model_id"], item["prompt_id"]): item for item in scores}
    sheet = Image.new("RGB", (416, 36 + 224 * len(prompts)), "#F4F5F7")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "IRIS DE BASE", fill="#171A20")
    draw.text((220, 12), "IRIS + LORA", fill="#171A20")
    for index, identifier in enumerate(prompts):
        y = 36 + 224 * index
        for x, model in ((12, "base"), (220, "lora")):
            item = by_pair[model, identifier]
            with Image.open(item["image_path"]) as image:
                sheet.paste(image.convert("RGB").resize((192, 192), Image.Resampling.NEAREST), (x, y))
            draw.text((x, y + 197), f"{identifier}    CLIP {item['clip_similarity_0_100']:.1f}", fill="#171A20")
    sheet.save(work / "comparison.png")
    print(json.dumps(summary, indent=2))


def evaluate(work, lora, clip, prompt_limit):
    from clip_evaluation import load_prompts, write_manifest_template

    catalog = load_prompts(CLIP_DIR / "prompts.jsonl")
    # Interleave families instead of taking only the first characters in the file.
    identifiers = sorted(catalog, key=lambda key: (key.rsplit("_", 1)[-1], key))
    prompts = {key: catalog[key] for key in identifiers[:prompt_limit]}
    prompt_file = work / "prompts.jsonl"
    seed = 42
    environment = {**dotenv_values(ROOT / "software/.env"), **os.environ}
    settings = {"prompts": prompts, "seed": seed, "width": 96, "height": 96, "steps": 12,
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
    prompt_file.write_text("".join(json.dumps({"prompt_id": key, "prompt": value}) + "\n"
                                   for key, value in prompts.items()), encoding="utf-8")
    manifest = work / "comparison.csv"
    if not manifest.exists():
        write_manifest_template(manifest, prompts, ["base", "lora"], [seed])
    for name, adapter in (("base", None), ("lora", lora)):
        asyncio.run(generate(work, name, adapter, prompts, seed))
    _, python = engine_interpreter()
    subprocess.run([str(python), __file__, "score", str(work), "--clip", str(clip),
                    "--prompts-file", str(prompt_file)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train", "evaluate", "score"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--atlas", type=Path, default=NOTEBOOKS / "dataset/atlas_work/sprite-pixelart-dataset")
    parser.add_argument("--clip", type=Path, default=DATA_HOME / "iris-pixelart/models/clip-vit-base-patch32")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--images", type=int, default=192)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--prompts-file", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.mode == "prepare":
        work.mkdir(parents=True, exist_ok=True)
        prepare(work, args.atlas, args.images)
    elif args.mode == "train":
        print(train(work, args.steps))
    elif args.mode == "evaluate":
        checkpoint = work / "weights/iris-lfm3-pilot/iris-lfm3-pilot.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        evaluate(work, checkpoint, args.clip, args.prompts)
    else:
        score(work, args.clip, args.prompts_file)


if __name__ == "__main__":
    main()
