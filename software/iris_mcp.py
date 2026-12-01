"""Expose local Iris-3B generation to MCP clients over stdio."""

from contextlib import asynccontextmanager, contextmanager
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import Annotated
from urllib.parse import quote
from uuid import uuid4

from anyio import to_thread
from dotenv import load_dotenv
import httpx
from mcp.server.fastmcp import Context, FastMCP, Image
from mcp.types import ImageContent, TextContent
from PIL import Image as PILImage
from pydantic import Field
import yaml


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".local"
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
MODEL_HOME = DATA_HOME / "iris-pixelart" / "models"
load_dotenv(ROOT / ".env")


def local_path(value):
    # Keep the venv interpreter symlink so Python finds its pyvenv.cfg.
    return Path(os.path.abspath(ROOT / Path(value).expanduser()))


def config_path(name, default):
    return local_path(os.environ.get(name) or default)


def require_files(directory, *names):
    for name in names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Required file is missing: {path}")


def model_config(staging):
    legacy_iris = STATE / "models" / "iris-3b"
    iris_default = legacy_iris if (legacy_iris / "config.yaml").is_file() else MODEL_HOME / "iris-3b"
    iris = config_path("IRIS_MODEL_DIR", iris_default)
    require_files(iris, "config.yaml", "model.safetensors")
    config = yaml.safe_load((iris / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The Iris config.yaml must contain a mapping.")
    text_encoder = config.get("text_encoder") or {}
    if not isinstance(text_encoder, dict):
        raise ValueError("text_encoder in the Iris config.yaml must contain a mapping.")
    configured_encoder = text_encoder.get("pretrained")
    if override := os.environ.get("IRIS_TEXT_ENCODER_DIR"):
        encoder = local_path(override)
    else:
        configured_path = iris / Path(configured_encoder).expanduser() if configured_encoder else None
        if configured_path and (configured_path / "config.json").is_file():
            encoder = Path(os.path.abspath(configured_path))
        else:
            encoder = MODEL_HOME / "qwen3-vl-4b"
    require_files(encoder, "config.json", "tokenizer.json")
    index = encoder / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        require_files(encoder, *sorted(shards))
    elif not any(path.is_file() for path in encoder.glob("*.safetensors")):
        raise FileNotFoundError(f"Local text encoder safetensors are missing: {encoder}")
    offload = float(os.environ.get("IRIS_OFFLOAD", "1.0"))
    if not 0 <= offload <= 1:
        raise ValueError("IRIS_OFFLOAD must be between 0 and 1.")
    model = {
        "arch": "iris3b", "name_or_path": str(iris), "te_name_or_path": str(encoder),
        # Keep both the Iris transformer and text encoder in unquantized BF16.
        "dtype": "bf16", "quantize": False,
        "te_dtype": "bf16", "quantize_te": False, "low_vram": True,
        "layer_offloading": offload > 0,
        "layer_offloading_transformer_percent": offload,
        "layer_offloading_text_encoder_percent": offload,
    }
    if value := os.environ.get("IRIS_LORA_PATH"):
        lora = local_path(value)
        if lora.suffix != ".safetensors" or not lora.is_file():
            raise FileNotFoundError(f"Local LoRA safetensors file is missing: {lora}")
        model.update(lora_mode="hook", loras=[{"path": str(lora), "strength": 1.0}])
    if configured_encoder != str(encoder):
        # AI Toolkit loads the tokenizer from the Iris YAML independently of
        # te_name_or_path. Give it a local YAML without editing the source model.
        staging.mkdir(exist_ok=True)
        config["text_encoder"] = text_encoder
        text_encoder["pretrained"] = str(encoder)
        (staging / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        link = staging / "model.safetensors"
        target = iris / "model.safetensors"
        if not link.is_symlink() or link.resolve() != target.resolve():
            link.symlink_to(target)
        model["name_or_path"] = str(staging)
    return model


class IrisEngine:
    def __init__(self, staging):
        self.lock = Lock()
        self.client = httpx.Client(trust_env=False)
        self.process = None
        self.endpoint = None
        self.staging = staging
        self.model = None

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None
        self.endpoint = None

    @contextmanager
    def connect(self):
        with self.lock:
            if self.model is None:
                self.model = model_config(self.staging)
            if not self.process or self.process.poll() is not None:
                self.start()
            yield self.endpoint

    def start(self):
        toolkit = config_path("IRIS_AI_TOOLKIT_DIR", DATA_HOME / "iris-pixelart/ai-toolkit")
        python = config_path("IRIS_ENGINE_PYTHON", toolkit / "venv/bin/python")
        require_files(toolkit, "run.py", "extensions_built_in/inference_engine/README.md")
        require_files(python.parent, python.name)
        job = STATE / "runs" / uuid4().hex
        job.mkdir(parents=True, mode=0o700)
        config = job / "engine-config.json"
        config.write_text(json.dumps({
            "job": "extension",
            "config": {"name": "iris_mcp", "process": [{
                "type": "InferenceEngine", "device": "cuda:0",
                "engine": {"job_folder": str(job)},
            }]},
        }), encoding="utf-8")
        log = job / "engine.log"
        with log.open("wb") as stream:
            self.process = subprocess.Popen(
                [str(python), str(toolkit / "run.py"), str(config)], cwd=toolkit,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                     "PYTHONUNBUFFERED": "1"},
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and self.process.poll() is None:
                try:
                    endpoint = json.loads((job / "engine.json").read_bytes())
                    port = int(endpoint["port"])
                    token = endpoint["token"]
                    if endpoint["host"] != "127.0.0.1" or not 0 < port < 65536 or not token:
                        raise RuntimeError("AI Toolkit must provide an authenticated loopback endpoint.")
                    url = f"http://127.0.0.1:{port}"
                    health = self.client.get(url + "/health", timeout=2)
                    if health.is_success and health.json().get("ok") is True:
                        self.endpoint = (url, {"X-Engine-Token": token})
                        return
                except (FileNotFoundError, ValueError, httpx.TransportError):
                    pass
                time.sleep(0.25)
            raise RuntimeError(f"AI Toolkit did not start. See {log}")
        except BaseException:
            self.stop()
            raise


@asynccontextmanager
async def lifespan(_server):
    with TemporaryDirectory(prefix="iris-mcp-") as temporary:
        engine = IrisEngine(Path(temporary) / "iris-3b")
        try:
            yield engine
        finally:
            engine.stop()
            engine.client.close()


mcp = FastMCP("Iris-3B Pixel Art", lifespan=lifespan)
Size = Annotated[int, Field(ge=32, le=512, multiple_of=16)]
Prompt = Annotated[str, Field(min_length=1, max_length=3000)]
HexColor = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]
Palette = Annotated[list[HexColor], Field(min_length=1, max_length=256)]


def apply_palette(png, palette):
    """Map the RGB image to the requested colors without dithering."""
    entries = b"".join(bytes.fromhex(color[1:]) for color in palette)
    reference = PILImage.new("P", (1, 1))
    # Pillow expects a 256-slot palette. Repeat an allowed color in unused slots.
    reference.putpalette(entries + entries[-3:] * (256 - len(palette)))
    with PILImage.open(BytesIO(png)) as source:
        mapped = source.convert("RGB").quantize(palette=reference, dither=PILImage.Dither.NONE).convert("RGB")
    used = {"#" + bytes(color).hex().upper() for _, color in mapped.getcolors(maxcolors=256)}
    output = BytesIO()
    mapped.save(output, format="PNG")
    return output.getvalue(), [color for color in palette if color in used]


@mcp.tool(structured_output=False)
async def generate_sprite(
    ctx: Context,
    prompt: Prompt,
    width: Size = 96,
    height: Size = 96,
    seed: Annotated[int, Field(ge=0, le=2147483647)] = 42,
    steps: Annotated[int, Field(ge=1, le=100)] = 30,
    guidance: Annotated[float, Field(ge=0, le=12)] = 3.0,
    negative_prompt: Annotated[str, Field(max_length=3000)] = "",
    palette: Palette | None = None,
) -> list[TextContent | ImageContent]:
    """Generate an RGB PNG sprite. Optional palette (#RRGGBB) restricts every output pixel."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt must contain text.")
    palette = list(dict.fromkeys(color.upper() for color in palette)) if palette is not None else None
    if palette and len(palette) <= 16:
        prompt += "\nUse this limited color palette: " + ", ".join(palette) + "."
    engine: IrisEngine = ctx.request_context.lifespan_context
    return await to_thread.run_sync(render, engine, {
        "prompt": prompt, "negative_prompt": negative_prompt,
        "width": width, "height": height, "seed": seed,
        "num_inference_steps": steps, "guidance_scale": guidance, "output_ext": "png",
    }, palette)


def render(engine, sample, palette):
    with engine.connect() as (url, headers):
        response = engine.client.post(url + "/generate", headers=headers, timeout=3600, json={
            "model": engine.model, "wait": True, "sample": sample,
        })
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "done" or not payload.get("results"):
            raise RuntimeError(payload.get("error") or "AI Toolkit did not produce an image.")
        result = payload["results"][0]
        name = result.get("relpath") or Path(result["path"]).name
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise RuntimeError("Unexpected output path from AI Toolkit.")
        png = engine.client.get(url + "/outputs/" + quote(name, safe="/"), headers=headers, timeout=60)
        png.raise_for_status()
        if not png.content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("AI Toolkit output is not a PNG.")
        expected_size = sample["width"], sample["height"]
        with PILImage.open(BytesIO(png.content)) as decoded:
            if decoded.size != expected_size:
                raise RuntimeError(f"AI Toolkit returned {decoded.size}, expected {expected_size}.")
            decoded.verify()
    output = STATE / "generated" / f"iris-{uuid4().hex}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    data = png.content
    metadata = {
        "path": str(output), "seed": result.get("seed", sample["seed"]),
        "width": sample["width"], "height": sample["height"],
    }
    if engine.model.get("loras"):
        metadata["lora"] = Path(engine.model["loras"][0]["path"]).name
    if palette is not None:
        data, used = apply_palette(data, palette)
        metadata.update(palette=palette, colors_used=used)
    output.write_bytes(data)
    return [
        TextContent(type="text", text=json.dumps(metadata)),
        Image(data=data, format="png").to_image_content(),
    ]


if __name__ == "__main__":
    mcp.run(transport="stdio")
