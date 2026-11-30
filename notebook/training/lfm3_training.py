"""Read published Atlas annotations and build LoRA conditioning text."""

import gzip
import hashlib
import json
import re
from collections import Counter

from sprite_taxonomy import clean_caption


CHECKPOINTS = "annotations/lfm3_vl_bf16/checkpoints/"
EXPORT = "annotations_lfm3.jsonl.gz"
MODEL = "LiquidAI/LFM3-VL-2B"
ROW_FIELDS = (
    "asset_id", "source", "labels", "caption_candidate", "caption_status",
    "review_status", "rights_status", "need_rework", "model", "dataset_revision",
    "run_config_id", "source_image_sha256",
)
VIEW_TEXT = {
    "front": "front view", "side": "side view", "back": "back view",
    "three_quarter": "three-quarter view",
}
POSE_TEXT = {
    "standing": "standing", "airborne": "airborne", "crouching": "crouching",
    "lying": "lying down", "prone": "lying prone", "flying": "flying",
    "kneeling": "kneeling",
}


def load_annotations(atlas, checkpoint_ids=None):
    """Default to the newest cumulative export per run; allow an explicit list."""
    paths = set(atlas.paths(CHECKPOINTS))
    manifests = atlas.hydrate(sorted(
        path for path in paths if path.endswith("/manifest.json")
        and path.removesuffix("manifest.json") + EXPORT in paths
    ))
    entries = {}
    for path, local in manifests.items():
        meta = json.loads(local.read_bytes())
        if (meta.get("model"), meta.get("weight_dtype"), meta.get("quantization")) == (MODEL, "bfloat16", None):
            entries[path.split("/")[-2]] = meta
    if checkpoint_ids is None:
        latest = {}
        for name in sorted(entries):
            latest[entries[name]["run_config_id"]] = name
        selected = sorted(latest.values())
    else:
        selected = sorted(set(checkpoint_ids))
    if not selected or set(selected) - entries.keys():
        raise ValueError(f"Choisis des checkpoints LFM3 BF16 disponibles : {sorted(entries)}")

    exports = {name: f"{CHECKPOINTS}{name}/{EXPORT}" for name in selected}
    local = atlas.hydrate(exports.values())
    by_image = {}
    for name in selected:
        meta = entries[name]
        count = 0
        with gzip.open(local[exports[name]], "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                count += 1
                if row.get("model") != MODEL or row.get("run_config_id") != meta["run_config_id"]:
                    raise ValueError(f"Annotation incompatible dans {name}, ligne {count}")
                path = row["source"]["dataset_path"]
                digest = row["source_image_sha256"]
                key = (path, digest)
                by_image[key] = {field: row.get(field) for field in ROW_FIELDS}
                by_image[key]["annotation_checkpoint"] = name
                measurements = row.get("measurements") or {}
                by_image[key]["annotated_size"] = [measurements.get("width"), measurements.get("height")]
        if count != meta["annotations"]:
            raise ValueError(f"{name} : {count} annotations lues, {meta['annotations']} attendues.")
    return list(by_image.values()), {name: entries[name]["annotations"] for name in selected}


def match_images(atlas, candidates):
    """Verify the bytes of selected PNGs, including published sprite crops."""
    available = atlas.hydrate((row["source"]["dataset_path"] for row in candidates), allow_missing=True)
    paths = {}
    hashes = {}
    seen = set()
    skipped = Counter()
    accepted = []
    for row in candidates:
        name = row["source"]["dataset_path"]
        path = available.get(name)
        if path is None:
            skipped["missing"] += 1
            continue
        if name not in hashes:
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest() if data.startswith(b"\x89PNG\r\n\x1a\n") else None
        digest = hashes[name]
        if digest is None or digest != row["source_image_sha256"]:
            skipped["non_png_or_changed"] += 1
        elif digest in seen or row["asset_id"] in paths:
            skipped["duplicate"] += 1
        else:
            seen.add(digest)
            paths[row["asset_id"]] = path
            accepted.append(row)
    return accepted, paths, skipped


def training_caption(text, labels, canvas_size, *, mode, composited_alpha):
    """Keep the caption in English and describe the actual RGB training image."""
    text = clean_caption(text)
    if composited_alpha:
        text = re.sub(r"\btransparent background\b", "plain white background", text, flags=re.I)
        if not re.search(r"\bbackground\b", text, flags=re.I):
            text = text.rstrip(" .") + " on a plain white background."
    if mode == "caption_only":
        return text
    if mode != "visual_tags":
        raise ValueError(f"Mode de caption inconnu : {mode}")
    width, height = canvas_size
    tags = ["sprite", "pixel art", f"{width}x{height}"]
    for field, mapping in (("view", VIEW_TEXT), ("pose", POSE_TEXT)):
        tag = mapping.get(labels.get(field))
        if tag:
            tags.append(tag)
    return ", ".join(tags) + "\n\n" + text
