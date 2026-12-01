#!/usr/bin/env python3
"""Prepare a quality-filtered, multi-resolution Iris dataset from DeepSeek Atlas captions."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "notebook/dataset"), str(ROOT / "notebook/training"), str(ROOT / "software")]

from atlas_dataset import AtlasDataset
from iris_experiment import (EFFECT_CAPTION, EXCLUDED_COLLECTIONS, INTERFACE_CAPTION,
                             NON_PIXEL_ASSETS, TERRAIN_CAPTION, source_collection)
from lfm3_training import training_caption

RUN_ID = "d7ede5819e1a-2f947321d23b"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
ANNOTATION_COMMIT = "3e9a1c131675325f9113caec8267415b97e320cf"
SHARDS = (
    ("annotations/deepseek_v4_1_flash_1017/d7ede5819e1a-2f947321d23b/shards/000010000", 10_000),
    ("annotations/deepseek_v4_1_flash_1017/d7ede5819e1a-2f947321d23b/shards/000011523", 1_523),
)
DB_PATH = ROOT / "notebook/dataset/atlas_work/openrouter-deepseek-v1" / RUN_ID / "results.sqlite3"
ATLAS_ROOT = ROOT / "notebook/dataset/atlas_work/sprite-pixelart-dataset"
DEFAULT_WORK = ROOT / "software/.local/training/iris-deepseek-11523-v11-20261201"
MAX_SIDE = 256

CHARACTERS = {"human_like", "anthropomorphic", "humanoid_robotic", "humanoid_unspecified"}
CREATURES = {"animal_like", "insect_like", "arachnid_like", "serpentine", "aquatic_like",
             "amorphous", "plant_like", "mechanical_non_humanoid", "non_humanoid_unspecified",
             "animate_unspecified"}
ASSET_FAMILIES = {"background": "environment", "tile_set": "tile",
                  "interface_element": "interface", "font_glyph": "interface"}
SUBJECT_FAMILIES = (dict.fromkeys(CHARACTERS, "character") | dict.fromkeys(CREATURES, "creature") |
                    {"object": "object", "weapon": "object", "armor": "object", "projectile": "object",
                     "environment": "environment", "effect": "effect", "interface": "interface",
                     "typography": "interface"})


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_digest(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()


def published_annotations(atlas: AtlasDataset, rows: list[dict]) -> None:
    """Require the local resumable queue to match both already-pushed Atlas shards."""
    import pyarrow.parquet as pq

    git_dir = Path(subprocess.check_output(
        ["git", "-C", str(atlas.root), "rev-parse", "--absolute-git-dir"], text=True).strip())
    published = set()
    for prefix, expected_count in SHARDS:
        manifest_path = f"{prefix}/manifest.json"
        parquet_path = f"{prefix}/annotations.parquet"
        manifest = json.loads(subprocess.check_output(
            ["git", "-C", str(atlas.root), "show", f"{ANNOTATION_COMMIT}:{manifest_path}"], text=True))
        if manifest.get("annotations") != expected_count or manifest.get("caption_column") != "deepseek_caption":
            raise ValueError(f"Manifeste Atlas inattendu pour {prefix}.")
        pointer = subprocess.check_output(
            ["git", "-C", str(atlas.root), "show", f"{ANNOTATION_COMMIT}:{parquet_path}"], text=True)
        oid = next(line.split()[1][7:] for line in pointer.splitlines() if line.startswith("oid sha256:"))
        object_path = git_dir / "lfs/objects" / oid[:2] / oid[2:4] / oid
        if not object_path.is_file():
            subprocess.run(["git", "-C", str(atlas.root), "lfs", "fetch",
                            f"--include={parquet_path}", "--exclude=", "origin", ANNOTATION_COMMIT], check=True)
        table = pq.read_table(object_path, columns=["dataset_path", "source_image_sha256", "deepseek_caption"])
        if table.num_rows != expected_count:
            raise ValueError(f"Parquet Atlas incomplet pour {prefix}.")
        for path, digest, caption in zip(table["dataset_path"].to_pylist(),
                                         table["source_image_sha256"].to_pylist(),
                                         table["deepseek_caption"].to_pylist()):
            if not caption or not caption.strip():
                raise ValueError(f"Caption absente dans Atlas pour {path}.")
            key = (path, digest)
            if key in published:
                raise ValueError(f"Doublon entre les shards Atlas : {path}")
            published.add(key)
    local = {(row["source"]["dataset_path"], row["source_image_sha256"]) for row in rows}
    if len(published) != 11_523 or published != local:
        raise ValueError(f"La base locale ({len(local)}) ne correspond pas aux {len(published)} lignes Atlas.")


def asset_family(row: dict, collection: str) -> str | None:
    labels = row["labels"]
    asset = labels.get("asset_type")
    family = ASSET_FAMILIES.get(asset)
    if asset == "single_sprite":
        family = SUBJECT_FAMILIES.get(labels.get("subject_type"))
    caption = row["caption_candidate"]
    if asset in {"single_sprite", "background"} and collection.startswith("kenney") and TERRAIN_CAPTION.search(caption):
        family = "tile"
    if asset == "single_sprite" and EFFECT_CAPTION.search(caption):
        family = "effect"
    if asset == "single_sprite" and INTERFACE_CAPTION.search(caption):
        family = "interface"
    return family


def quality_family(row: dict) -> tuple[str | None, str | None]:
    """Retain clean pixel-art examples; allow label fallbacks when visual quality is clean."""
    source = row["source"]["dataset_path"]
    labels = row["labels"]
    caption = row["caption_candidate"] or ""
    width, height = row["measurements"]["width"], row["measurements"]["height"]
    if row.get("training_excluded"):
        return None, "training_excluded"
    if not source.startswith("data/") or NON_PIXEL_ASSETS.search(caption):
        return None, "source_or_nonpixel"
    collection = source_collection(source)
    if collection in EXCLUDED_COLLECTIONS or re.search(r"(?:^|[-_/])mask(?:[-_.\\/]|$)", source, re.I):
        return None, "excluded_collection_or_mask"
    family = asset_family(row, collection)
    if not width or not height or max(width, height) > MAX_SIDE:
        return None, "resolution"
    if not family:
        return None, "unmapped_asset_family"
    if labels.get("render_family") != "pixel_art":
        return None, "not_pixel_art"
    if labels.get("visual_quality") != "clean":
        return None, "visual_quality"
    # Fallbacks affect labels, not a clean caption. They remain marked in the manifest.
    if row.get("need_rework") is not False and not row.get("normalization_warnings"):
        return None, "needs_rework"
    if row["review_status"] == "model_schema_validated_with_fallbacks" and labels.get("visual_quality") != "clean":
        return None, "fallback_visual_quality"
    asset = labels.get("asset_type")
    if (asset == "single_sprite" and family not in {"environment", "tile"}
            and labels.get("background_type") not in {"transparent", "solid_color"}):
        return None, "ambiguous_character_background"
    if not caption.strip():
        return None, "missing_caption"
    band = next(bound for bound in (48, 96, 160, 256) if max(width, height) <= bound)
    return family, f"{family}:{band}"


def load_rows() -> list[dict]:
    connection = sqlite3.connect(DB_PATH)
    rows = [json.loads(result) for (result,) in connection.execute("select result from success order by seq")]
    connection.close()
    if len(rows) != 11_523:
        raise ValueError(f"11,523 annotations attendues, {len(rows)} trouvées dans la base.")
    if any(row.get("model") != MODEL or row.get("run_config_id") != RUN_ID for row in rows):
        raise ValueError("La base contient une annotation d’un autre modèle ou run.")
    return rows


def prepare(work: Path) -> dict:
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Le dossier d’entraînement existe déjà et n’est pas vide : {work}")
    rows = load_rows()
    atlas = AtlasDataset(ROOT, checkout=ATLAS_ROOT, refresh=False)
    if atlas.revision != "d7ede5819e1a40ee149a1df37212bf14a5bf6942":
        raise ValueError(f"Révision des images Atlas inattendue : {atlas.revision}")
    published_annotations(atlas, rows)

    strata: dict[tuple[str, int], deque] = defaultdict(deque)
    rejected = Counter()
    rng = random.Random(42)
    rng.shuffle(rows)
    for row in rows:
        family, stratum = quality_family(row)
        if not family:
            rejected[stratum or "unknown"] += 1
            continue
        source = row["source"]["dataset_path"]
        strata[family, int(stratum.rsplit(":", 1)[1])].append((row, family, source_collection(source)))
    candidate_count = sum(map(len, strata.values()))
    collection_cap = max(1, len(rows) // 4)
    active = deque(sorted(strata))
    selected, collection_counts = [], Counter()
    while active:
        key = active.popleft()
        queue = strata[key]
        while queue:
            item = queue.popleft()
            if collection_counts[item[2]] >= collection_cap:
                continue
            selected.append(item)
            collection_counts[item[2]] += 1
            break
        if queue:
            active.append(key)
    if not selected:
        raise RuntimeError("Aucune annotation DeepSeek ne satisfait les filtres de qualité.")

    image_root = work / "train"
    image_root.mkdir(parents=True, exist_ok=True)
    hydrated = atlas.hydrate((row["source"]["dataset_path"] for row, _, _ in selected),
                             allow_missing=True, checkout_filter=True)
    manifests, seen_hashes, seen_pixels = [], set(), set()
    for index, (row, family, collection) in enumerate(selected, 1):
        source = row["source"]["dataset_path"]
        path = hydrated.get(source)
        if path is None:
            raise FileNotFoundError(f"Image Atlas absente : {source}")
        digest = row["source_image_sha256"]
        if sha256(path) != digest:
            raise ValueError(f"Hash Atlas différent de l’annotation : {source}")
        with Image.open(path) as original:
            sprite = original.convert("RGBA")
        if sprite.getchannel("A").getbbox() is None:
            raise ValueError(f"Sprite vide passé le filtre : {source}")
        if max(sprite.size) > MAX_SIDE:
            raise ValueError(f"Sprite trop grand passé le filtre : {source}")
        canvas_size = tuple(((dimension + 15) // 16) * 16 for dimension in sprite.size)
        alpha = sprite.getchannel("A").getextrema()[0] < 255
        corners = [sprite.getpixel((x, y)) for x in (0, sprite.width - 1)
                   for y in (0, sprite.height - 1)]
        matte = corners[0] if not alpha and len(set(corners)) == 1 else "white"
        canvas = Image.new("RGBA", canvas_size, matte)
        canvas.alpha_composite(sprite, ((canvas.width - sprite.width) // 2,
                                        (canvas.height - sprite.height) // 2))
        canvas = canvas.convert("RGB")
        pixels = image_digest(canvas)
        if digest in seen_hashes or pixels in seen_pixels:
            raise ValueError(f"Doublon exact dans le jeu préparé : {source}")
        seen_hashes.add(digest)
        seen_pixels.add(pixels)
        text = training_caption(row["caption_candidate"], row["labels"], canvas_size,
                                mode="caption_only", composited_alpha=alpha)
        target = image_root / digest
        canvas.save(target.with_suffix(".png"))
        target.with_suffix(".txt").write_text(text, encoding="utf-8")
        manifests.append({
            "asset_id": row["asset_id"], "source": source, "image_sha256": digest,
            "annotation_model": MODEL, "annotation_run": RUN_ID,
            "annotation_review_status": row["review_status"],
            "normalization_warnings": row.get("normalization_warnings", []),
            "caption": text, "asset_family": family,
            "annotated_size": [sprite.width, sprite.height], "canvas_size": list(canvas_size),
            "review_status": row["review_status"], "rights_status": row.get("rights_status") or "unknown",
            "labels": row["labels"],
        })
        if index % 1000 == 0:
            print(f"{index:,}/{len(selected):,} sprites prepared", flush=True)
    atlas._check_revision()

    summary = {
        "dataset_name": "Iris V1.1 DeepSeek Atlas training set",
        "annotation_model": MODEL,
        "annotation_run": RUN_ID,
        "annotation_count": len(rows),
        "eligible_candidate_count": candidate_count,
        "training_image_count": len(manifests),
        "atlas_revision": atlas.revision,
        "atlas_asset_revision": atlas.revision,
        "atlas_annotation_commit": ANNOTATION_COMMIT,
        "annotation_shards": [{"path": path, "annotations": count} for path, count in SHARDS],
        "caption_column": "deepseek_caption",
        "max_resolution": MAX_SIDE,
        "bucket_multiple": 16,
        "filters": {"pixel_art_only": True, "visual_quality": "clean", "exclude_training_excluded": True,
                    "allow_clean_captions_with_label_fallbacks": True,
                    "collection_cap": collection_cap, "rejected": dict(rejected)},
        "asset_families": dict(Counter(row["asset_family"] for row in manifests)),
        "collections": dict(collection_counts),
        "canvas_sizes": dict(Counter("x".join(map(str, row["canvas_size"])) for row in manifests)),
        "review_status_counts": dict(Counter(row["review_status"] for row in manifests)),
        "rights_status_counts": dict(Counter(row["rights_status"] for row in manifests)),
        "training_manifest_sha256": None,
    }
    dataset = {**summary, "pairs": manifests}
    dataset_path = work / "dataset.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary["training_manifest_sha256"] = sha256(dataset_path)
    (work / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "annotation_count", "eligible_candidate_count", "training_image_count", "max_resolution",
        "asset_families", "review_status_counts", "rights_status_counts", "filters")},
        indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", nargs="?", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    prepare(args.work.expanduser().resolve())


if __name__ == "__main__":
    main()
