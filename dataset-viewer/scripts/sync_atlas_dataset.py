"""Refresh the Atlas Git checkout and build the lightweight image index."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIEWER_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = VIEWER_ROOT / "datasets" / "atlas"
INDEX_FILE = DATASET_DIR / "viewer-index.json"
REVISION_FILE = DATASET_DIR / "revision.txt"
STATUS_FILE = DATASET_DIR / ".viewer-sync-status.json"
sys.path.insert(0, str(PROJECT_ROOT / "notebook" / "dataset"))

from atlas_dataset import AtlasDataset  # noqa: E402


def write_status(**values: object) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    status = {"updatedAt": time.time(), **values}
    temporary = STATUS_FILE.with_name(f".viewer-sync-status-{os.getpid()}.tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    temporary.replace(STATUS_FILE)


def build_index(atlas: AtlasDataset) -> int:
    tracked = atlas.paths("data")
    files = set(tracked)
    images = sorted(path for path in tracked if PurePosixPath(path).suffix.lower() == ".png")
    rows: list[dict[str, str]] = []
    total = len(images)
    write_status(status="indexing", done=0, total=total, message="Indexation des images du dépôt Atlas", revision=atlas.revision)

    for position, image_name in enumerate(images, start=1):
        image_path = PurePosixPath(image_name)
        caption_name = str(image_path.with_suffix(".txt"))
        caption = ""
        if caption_name in files:
            try:
                path = atlas.path(caption_name)
                if path.is_file() and not AtlasDataset.is_pointer(path):
                    caption = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
        rows.append({
            "path": image_name,
            "caption": caption,
            "folder": image_path.parent.name,
            "name": image_path.stem,
        })
        if position % 2000 == 0:
            write_status(status="indexing", done=position, total=total, message="Indexation des images du dépôt Atlas", revision=atlas.revision)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    temporary = INDEX_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(INDEX_FILE)
    return len(rows)


def main() -> int:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    write_status(status="fetching", done=0, total=0, message="Synchronisation du dépôt Atlas par SSH")
    try:
        atlas = AtlasDataset(PROJECT_ROOT, refresh=True)
        count = build_index(atlas)
        temporary_revision = REVISION_FILE.with_suffix(".tmp")
        temporary_revision.write_text(atlas.revision + "\n", encoding="utf-8")
        temporary_revision.replace(REVISION_FILE)
        write_status(status="complete", done=count, total=count, images=count, revision=atlas.revision,
                     source=atlas.url, message="Index Atlas synchronisé ; les images sont chargées à la demande via Git LFS")
        print(f"Atlas {atlas.revision[:12]} · {count:,} images indexées", flush=True)
        return 0
    except Exception as error:
        message = f"Synchronisation Atlas impossible ({type(error).__name__}). Vérifie le clone SSH et Git LFS."
        write_status(status="error", done=0, total=0, message=message)
        print(message, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
