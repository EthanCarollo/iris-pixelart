#!/usr/bin/env python3
"""Resume DeepSeek vision annotations and append Parquet shards to Atlas."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from annotate_mirage import prepare_image
from lfm3_schema import load_taxonomies, json_schema, prompt, validate

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "notebook/dataset"))
from atlas_dataset import ATLAS_URL, AtlasDataset

MODEL = "deepseek/deepseek-v4.1-flash-1017"
API = "https://openrouter.ai/api/v1"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
STEP = 10_000
RUN_ROOT = ROOT / "notebook/dataset/atlas_work/openrouter-deepseek-v1"
DEFAULT_KEY = Path.home() / ".config/iris-pixelart/openrouter.key"
DETAIL = """
Write a detailed caption in natural English for pixel-art conditioning. Start with A or An.
Aim for 45–70 words in two or three complete sentences, under 640 characters. Describe
silhouette, orientation, pose, two or three distinctive structures with their colors and
locations, and the pixel style or background where useful. Use fewer words for simple
icons. For a sheet, describe the layout and repeated or varying elements. Never guess a
game, identity, material, gameplay function, or unobserved movement. Use neutral terms
for ambiguous details. Use the measured original dimensions and transparency.
"""


def request(token, endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    with urlopen(Request(API + endpoint, data=data, headers=headers), timeout=90) as response:
        return json.load(response)


def api_contract():
    dimensions, leaves, documents = load_taxonomies()
    schema = json_schema(dimensions, leaves)
    # Python enforces the format constraints unsupported by some providers.
    caption = schema["properties"]["caption_candidate"]
    for key in ("minLength", "maxLength", "pattern"):
        caption.pop(key, None)
    for field in schema["properties"]["labels"]["properties"].values():
        for key in ("minItems", "maxItems", "uniqueItems"):
            field.pop(key, None)
    instructions = prompt(dimensions, leaves).split("\nWrite caption_candidate FIRST")[0] + DETAIL
    return dimensions, leaves, documents, schema, instructions


def render_preview(path, is_sheet):
    image, measured = prepare_image(path, "white", False)
    limit = 768 if is_sheet else 384
    if max(image.size) > limit:
        ratio = limit / max(image.size)
    else:
        ratio = max(1, min(8, 320 // max(image.size)))
    size = tuple(max(1, round(side * ratio)) for side in image.size)
    if size != image.size:
        image = image.resize(size, Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    measured["model_input"].update(size=list(size), nearest_neighbor_scale=ratio,
                                  rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    measured["palette_hex"] = measured["palette_hex"][:32]
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(), measured


def normalize_prediction(parsed, dimensions, leaves):
    if not isinstance(parsed, dict):
        raise ValueError("model response is not a JSON object")
    caption = parsed.get("caption_candidate", parsed.get("caption"))
    raw = parsed.get("labels") if isinstance(parsed.get("labels"), dict) else parsed
    warnings = []
    labels = {}
    for field, options in leaves.items():
        value = raw.get(field) if isinstance(raw, dict) else None
        if dimensions[field].get("cardinality") == "multi_label":
            candidates = value if isinstance(value, list) else [value]
            valid = list(dict.fromkeys(item for item in candidates if isinstance(item, str) and item in options))
            invalid = (not isinstance(value, list) or len(valid) != len(value) or len(valid) != len(set(valid))
                       or (len(valid) > 1 and set(valid) & {"unknown", "not_applicable"}))
            if invalid:
                warnings.append(f"{field}: invalid or incomplete model labels mapped conservatively")
            if not valid or (len(valid) > 1 and set(valid) & {"unknown", "not_applicable"}):
                valid = ["unknown"]
            labels[field] = valid
        elif isinstance(value, str) and value in options:
            labels[field] = value
        else:
            labels[field] = "unknown"
            warnings.append(f"{field}: missing or invalid model label mapped to unknown")
    if isinstance(raw, dict):
        missing = set(leaves) - set(raw)
        extras = set(raw) - set(leaves) - {"caption", "caption_candidate"}
        if missing:
            warnings.append("missing taxonomy fields filled with unknown: " + ", ".join(sorted(missing)))
        if extras:
            warnings.append("unexpected taxonomy fields ignored: " + ", ".join(sorted(extras)))
    if not isinstance(caption, str):
        raise ValueError("missing caption_candidate")
    return {"labels": labels, "caption_candidate": caption}, warnings


def annotate(name, path, token, contract, revision, run_id, stop, attempts, route):
    dimensions, leaves, _, schema, instructions = contract
    is_sheet = name.startswith("source_sheets/")
    url, measured = render_preview(path, is_sheet)
    context = (f"Original size: {measured['width']}x{measured['height']}. "
               f"Transparency: {measured['has_transparency']}. "
               f"Measured palette class: {measured['palette_size']}. "
               f"Source sheet inventory: {is_sheet}.")
    errors = []
    cost = 0.0
    for attempt in range(attempts):
        if stop.is_set():
            raise InterruptedError("Run paused")
        correction = (" Correct the previous validation problem. Put taxonomy fields under `labels`, "
                      "use only the exact allowed leaf values or `unknown`, use arrays for multi-label "
                      "fields, and make `caption_candidate` start with A or An. Return only JSON."
                      if attempt and errors[-1].startswith("validation:") else "")
        payload = {
            "model": MODEL, "max_tokens": 620, "reasoning": {"enabled": False}, "temperature": 0.15,
            "provider": route["provider"],
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": [{"type": "text", "text": context + correction},
                                             {"type": "image_url", "image_url": {"url": url}}]},
            ],
            "response_format": route["format"],
        }
        try:
            response = request(token, "/chat/completions", payload)
            if response.get("error"):
                raise ValueError(f"provider response {response['error'].get('code')}")
            usage = response.get("usage") or {}
            cost += float(usage.get("cost") or 0)
            choice = response["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"finish reason {choice['finish_reason']}")
            parsed, normalization_warnings = normalize_prediction(
                json.loads(choice["message"]["content"]), dimensions, leaves)
            labels = parsed["labels"]
            labels["palette_size"] = measured["palette_size"]
            if measured["has_transparency"]:
                labels["background_type"] = "transparent"
            elif labels["background_type"] == "transparent":
                labels["background_type"] = "unknown"
                normalization_warnings.append("background_type: transparency contradicted by source alpha channel")
            if labels.get("background_type") in {"transparent", "solid_color"}:
                labels["background_scene"] = "not_applicable"
            validate(parsed, dimensions, leaves, measured["palette_size"], measured["has_transparency"])
            with path.open("rb") as source:
                image_hash = hashlib.file_digest(source, "sha256").hexdigest()
            return {
                "asset_id": hashlib.sha256(name.encode()).hexdigest()[:24],
                "source": {"dataset_path": name, "root": name.split("/", 1)[0],
                           "relative_path": name.split("/", 1)[1]},
                "source_image_sha256": image_hash, "dataset_revision": revision,
                "run_config_id": run_id, "model": MODEL, "served_model": response.get("model"),
                "provider": response.get("provider"), "generation_id": response.get("id"), "usage": usage,
                "caption_candidate": parsed["caption_candidate"].strip(), "caption_status": "generated",
                "labels": labels, "measurements": measured, "rights_status": None,
                "normalization_warnings": normalization_warnings,
                "review_status": "model_schema_validated_with_fallbacks" if normalization_warnings else "model_schema_validated",
                "need_rework": labels.get("visual_quality") != "clean" or bool(normalization_warnings),
                "training_excluded": is_sheet or not measured["visible_bbox"],
            }, cost
        except HTTPError as error:
            body = error.read(2048).decode(errors="replace")
            try:
                message = json.loads(body).get("error", {}).get("message", "")
            except ValueError:
                message = ""
            if error.code in {400, 401, 402, 403, 404}:
                stop.set()
                raise RuntimeError(f"OpenRouter HTTP {error.code}: {str(message)[:600]}") from None
            errors.append(f"HTTP {error.code}")
            wait = error.headers.get("Retry-After")
            stop.wait(min(60, float(wait)) if wait and wait.isdigit() else 2 ** (attempt + 1))
        except (URLError, TimeoutError, OSError) as exc:
            errors.append(type(exc).__name__)
            stop.wait(2 ** (attempt + 1))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            errors.append(f"validation: {exc}")
    return {"error": " | ".join(errors)}, cost


def inventory(atlas):
    paths = {name for name in atlas.paths("data", "source_sheets")
             if Path(name).suffix.lower() in EXTENSIONS}
    result = []
    for label in ("iris-atlas-46k-pilot", "iris-atlas-46k-mix"):
        manifest = ROOT / "software/.local/training" / label / "dataset.json"
        if manifest.is_file():
            for row in json.loads(manifest.read_text())["pairs"]:
                if row["source"] in paths:
                    paths.remove(row["source"])
                    result.append(row["source"])
    for root in ("data/", "source_sheets/"):
        group = sorted(name for name in paths if name.startswith(root))
        random.Random(42).shuffle(group)
        result.extend(group)
    return result


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def publish(atlas, staging, prefix, count):
    if git(atlas.root, "remote", "get-url", "origin").decode().strip() != ATLAS_URL:
        raise ValueError("Unexpected Atlas SSH origin")
    for attempt in range(3):
        git(atlas.root, "fetch", "--no-tags", "origin", "refs/heads/main")
        base = git(atlas.root, "rev-parse", "FETCH_HEAD").decode().strip()
        if git(atlas.root, "ls-tree", base, "--", prefix):
            remote = git(atlas.root, "show", f"{base}:{prefix}/manifest.json")
            if json.loads(remote) != json.loads((staging / "manifest.json").read_bytes()):
                raise ValueError(f"Conflicting Atlas checkpoint: {prefix}")
            return base
        with tempfile.TemporaryDirectory(prefix="deepseek-atlas-") as directory:
            tree = Path(directory) / "publish"
            git(atlas.root, "worktree", "add", "--detach", "--no-checkout", str(tree), base)
            try:
                git(tree, "read-tree", base)
                (tree / ".gitattributes").write_bytes(git(atlas.root, "show", f"{base}:.gitattributes"))
                shutil.copytree(staging, tree / prefix)
                git(tree, "add", "--", prefix)
                git(tree, "commit", "--quiet", "-m", f"feat(annotations): sync DeepSeek through {count} sprites")
                commit = git(tree, "rev-parse", "HEAD").decode().strip()
                try:
                    git(tree, "push", "origin", "HEAD:refs/heads/main")
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
                    continue
                return commit
            finally:
                git(atlas.root, "worktree", "remove", "--force", str(tree))
    raise RuntimeError("Atlas push could not be completed")


def sync(db, atlas, scope, run_id, start, end, total, fingerprint):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [json.loads(row[0]) for row in db.execute(
        "select result from success order by seq limit ? offset ?", (end - start, start))]
    if len(rows) != end - start:
        raise ValueError("Incomplete checkpoint rows")
    records = [{
        "asset_id": r["asset_id"], "dataset_path": r["source"]["dataset_path"],
        "source_image_sha256": r["source_image_sha256"], "atlas_revision": atlas.revision,
        "deepseek_caption": r["caption_candidate"], "labels": r["labels"],
        "width": r["measurements"]["width"], "height": r["measurements"]["height"],
        "has_transparency": r["measurements"]["has_transparency"],
        "visible_rgb_color_count": r["measurements"]["visible_rgb_color_count"],
        "training_excluded": r["training_excluded"], "need_rework": r["need_rework"],
        "review_status": r["review_status"], "model": MODEL,
        "normalization_warnings": r.get("normalization_warnings", []),
    } for r in rows]
    prefix = f"annotations/deepseek_v4_1_flash_1017/{run_id}/shards/{end:09}"
    with tempfile.TemporaryDirectory(prefix="deepseek-shard-", dir=scope) as temp:
        staging = Path(temp)
        with gzip.open(staging / "annotations.jsonl.gz", "wt", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        pq.write_table(pa.Table.from_pylist(records), staging / "annotations.parquet", compression="zstd")
        if pq.ParquetFile(staging / "annotations.parquet").metadata.num_rows != len(rows):
            raise ValueError("Parquet row count differs from the JSONL shard")
        manifest = {
            "model": MODEL, "run_config_id": run_id, "dataset_revision": atlas.revision,
            "start": start, "end": end, "annotations": len(rows), "total_inventory": total,
            "complete": end == total, "taxonomy_sha256": fingerprint, "caption_column": "deepseek_caption",
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        commit = publish(atlas, staging, prefix, end)
    with db:
        db.execute("insert into sync values (?, ?, ?)", (end, prefix, commit))
    print(f"Atlas sync {end:,}/{total:,}: {commit[:12]} · {prefix}", flush=True)


def run(args, token, atlas, scope, contract, fingerprint, run_id, route):
    db = sqlite3.connect(scope / "results.sqlite3")
    db.executescript("""
        pragma journal_mode=wal;
        pragma synchronous=normal;
        create table if not exists queue (seq integer primary key, path text unique);
        create table if not exists success (seq integer primary key, path text unique, result text);
        create table if not exists failure (path text primary key, error text, attempts integer);
        create table if not exists charges (cost real not null);
        create table if not exists sync (end_count integer primary key, prefix text, git_commit text);
    """)
    total = db.execute("select count(*) from queue").fetchone()[0]
    if not total:
        with db:
            db.executemany("insert into queue(path) values (?)", ((name,) for name in inventory(atlas)))
        total = db.execute("select count(*) from queue").fetchone()[0]
    start_count = done = db.execute("select count(*) from success").fetchone()[0]
    published = db.execute("select coalesce(max(end_count), 0) from sync").fetchone()[0]
    stop = threading.Event()
    auth = request(token, "/key")["data"]
    print(f"Run {run_id} · {total:,} tracked assets · {done:,} valid · "
          f"key remaining USD {auth.get('limit_remaining')}", flush=True)
    if auth.get("limit_remaining") is not None and auth["limit_remaining"] <= 0:
        stop.set()

    def checkpoint():
        nonlocal published
        boundary = min(published + STEP, total)
        while published < boundary <= done:
            sync(db, atlas, scope, run_id, published, boundary, total, fingerprint)
            published = boundary
            boundary = min(published + STEP, total)

    def store(name, result, cost):
        nonlocal done
        with db:
            if cost:
                db.execute("insert into charges values (?)", (cost,))
            if "error" in result:
                db.execute("""insert into failure values (?, ?, 1)
                              on conflict(path) do update set error=excluded.error, attempts=attempts+1""",
                           (name, result["error"]))
            else:
                db.execute("insert into success(path, result) values (?, ?)",
                           (name, json.dumps(result, ensure_ascii=False, separators=(",", ":"))))
                db.execute("delete from failure where path=?", (name,))
                done += 1
        if "error" not in result and (done == start_count + 1 or done % 100 == 0):
            spent = db.execute("select coalesce(sum(cost),0) from charges").fetchone()[0]
            print(f"{done:,}/{total:,} valid · USD {spent:.4f} reported", flush=True)

    checkpoint()
    cursor = 0
    reason = None
    preflight = start_count < 10
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        while not stop.is_set():
            auth = request(token, "/key")["data"]
            remaining = auth.get("limit_remaining")
            if remaining is not None and remaining <= args.budget_reserve:
                reason = (f"budget reserve reached · USD {remaining:.4f} remaining, "
                          f"USD {args.budget_reserve:.2f} reserved")
                break
            effective_batch = args.batch_size
            if remaining is not None and remaining > args.budget_reserve:
                recent_costs = [row[0] for row in db.execute(
                    "select cost from charges where cost>0 order by rowid desc limit 500")]
                recent_cost = (sorted(recent_costs)[int(0.90 * (len(recent_costs) - 1))]
                               if recent_costs else None)
                if recent_cost:
                    affordable = int((remaining - args.budget_reserve) * 0.80 / recent_cost)
                    if affordable < 1:
                        reason = (f"estimated request budget reached · USD {remaining:.4f} remaining, "
                                  f"USD {args.budget_reserve:.2f} reserved")
                        break
                    effective_batch = min(effective_batch, affordable)
            batch = db.execute("""select q.seq,q.path from queue q left join success s on s.path=q.path
                where q.seq>? and s.path is null order by q.seq limit ?""",
                               (cursor, 10 if preflight else effective_batch)).fetchall()
            if not batch:
                break
            cursor = batch[-1][0]
            names = [name for _, name in batch]
            hydrated = atlas.hydrate(names, allow_missing=True, checkout_filter=True)
            tasks = {}
            for name in names:
                if name not in hydrated:
                    store(name, {"error": "Atlas asset missing or still a Git LFS pointer"}, 0)
                    continue
                tasks[workers.submit(annotate, name, hydrated[name], token, contract, atlas.revision,
                                     run_id, stop, args.attempts, route)] = name
            for job in as_completed(tasks):
                name = tasks[job]
                try:
                    result, cost = job.result()
                except InterruptedError:
                    continue
                except RuntimeError as error:
                    reason = str(error)
                    stop.set()
                    continue
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    result, cost = {"error": str(error)[:350]}, 0
                store(name, result, cost)
                checkpoint()
            if preflight and done < 9:
                error = db.execute("select error from failure limit 1").fetchone()
                reason = reason or f"Preflight passed {done}/10: {error[0] if error else 'no valid response'}"
                stop.set()
            elif preflight:
                print(f"Preflight valid · {done} accepted · resuming with batches of {args.batch_size}", flush=True)
            preflight = False
            if args.budget_check_delay:
                stop.wait(args.budget_check_delay)
    checkpoint()
    if published < done:
        sync(db, atlas, scope, run_id, published, done, total, fingerprint)
        published = done
    failures = db.execute("select count(*) from failure").fetchone()[0]
    print(f"Stopped · {done:,}/{total:,} validated · {published:,} on Atlas · "
          f"{failures:,} unresolved · {reason or 'queue pass ended'}", flush=True)
    return 0 if done == total else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--work", type=Path, default=RUN_ROOT)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--budget-reserve", type=float, default=0.50,
                        help="Stop before starting another batch when this much key budget remains.")
    parser.add_argument("--budget-check-delay", type=float, default=0,
                        help="Wait between batches for billed usage to appear in the key balance.")
    parser.add_argument("--provider", choices=("deepseek", "low-cost"), default="deepseek",
                        help="Official DeepSeek route, or lower cost routes with strict JSON Schema.")
    args = parser.parse_args()
    if (min(args.workers, args.batch_size, args.attempts) < 1 or args.budget_reserve < 0
            or args.budget_check_delay < 0):
        parser.error("workers, batch-size and attempts must be positive, budget values cannot be negative")
    token = os.environ.get("OPENROUTER_API_KEY") or args.key_file.read_text().strip()
    if not token:
        parser.error("OpenRouter key is empty")
    atlas = AtlasDataset(ROOT, checkout=args.atlas, refresh=False)
    contract = api_contract()
    if args.provider == "deepseek":
        route = {
            "provider": {"only": ["deepseek"], "require_parameters": True,
                         "max_price": {"prompt": 0.30, "completion": 1.20}},
            "format": {"type": "json_object"},
        }
    else:
        route = {
            "provider": {"sort": "price", "data_collection": "deny", "require_parameters": True,
                         "max_price": {"prompt": 0.08, "completion": 0.635}},
            "format": {"type": "json_schema", "json_schema": {
                "name": "sprite_annotation", "strict": True, "schema": contract[3]}},
        }
    fingerprint = hashlib.sha256(json.dumps(contract[2], sort_keys=True).encode()).hexdigest()
    config_hash = hashlib.sha256(json.dumps([MODEL, atlas.revision, fingerprint, contract[3], contract[4], route],
                                        sort_keys=True).encode()).hexdigest()[:12]
    run_id = f"{atlas.revision[:12]}-{config_hash}"
    scope = args.work.resolve() / run_id
    scope.mkdir(parents=True, exist_ok=True)
    with (scope / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args, token, atlas, scope, contract, fingerprint, run_id, route)


if __name__ == "__main__":
    raise SystemExit(main())
