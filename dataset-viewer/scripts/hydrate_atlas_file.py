"""Hydrate one selected Atlas Git LFS object for the image viewer."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "notebook" / "dataset"))

from atlas_dataset import AtlasDataset  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print("Expected one Atlas image path", file=sys.stderr)
        return 2
    path = sys.argv[1].replace("\\", "/")
    if not path.startswith("data/") or ".." in path.split("/") or not path.lower().endswith(".png"):
        print("Invalid Atlas image path", file=sys.stderr)
        return 2
    try:
        atlas = AtlasDataset(PROJECT_ROOT, refresh=False)
        hydrated = atlas.hydrate([path])[path]
        with hydrated.open("rb") as image:
            if image.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Hydrated asset is not a PNG")
        return 0
    except Exception as error:
        print(f"Could not hydrate Atlas image ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
