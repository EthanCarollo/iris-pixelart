"""Expose local Iris-3B generation to MCP clients over stdio."""

from contextlib import asynccontextmanager, contextmanager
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
from pydantic import Field
import yaml


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".local"
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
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
    iris = config_path("IRIS_MODEL_DIR", ".local/models/iris-3b")
    require_files(iris, "config.yaml", "model.safetensors")
    config = yaml.safe_load((iris / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The Iris config.yaml must contain a mapping.")
    text_encoder = config.get("text_encoder") or {}
    if not isinstance(text_encoder, dict):
        raise ValueError("text_encoder in the Iris config.yaml must contain a mapping.")
    configured_encoder = text_encoder.get("pretrained")
    encoder_value = os.environ.get("IRIS_TEXT_ENCODER_DIR") or configured_encoder
    if not encoder_value:
        raise ValueError("Set IRIS_TEXT_ENCODER_DIR or text_encoder.pretrained in the Iris config.")
    encoder = (local_path(encoder_value) if os.environ.get("IRIS_TEXT_ENCODER_DIR")
               else Path(os.path.abspath(iris / Path(encoder_value).expanduser())))
    require_files(encoder, "config.json", "tokenizer.json")
    if not any(encoder.glob("*.safetensors")):
        raise FileNotFoundError(f"Local text encoder safetensors are missing: {encoder}")
    offload = float(os.environ.get("IRIS_OFFLOAD", "1.0"))
    if not 0 <= offload <= 1:
        raise ValueError("IRIS_OFFLOAD must be between 0 and 1.")
    model = {
        "arch": "iris3b", "name_or_path": str(iris), "te_name_or_path": str(encoder),
        "dtype": "bf16", "quantize": True, "qtype": "qfloat8",
        "quantize_te": True, "qtype_te": "qfloat8", "low_vram": True,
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
        (staging / "model.safetensors").symlink_to(iris / "model.safetensors")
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


@mcp.tool(structured_output=False)
async def generate_sprite(
    ctx: Context,
    prompt: Prompt,
    width: Size = 96,
    height: Size = 96,
    seed: Annotated[int, Field(ge=0, le=2147483647)] = 42,
    steps: Annotated[int, Field(ge=1, le=60)] = 30,
    guidance: Annotated[float, Field(ge=0, le=12)] = 3.0,
    negative_prompt: Annotated[str, Field(max_length=3000)] = "",
) -> list[TextContent | ImageContent]:
    """Generate a pixel art sprite as RGB PNG. Describe the subject, view, pose and background."""
    if not prompt.strip():
        raise ValueError("Prompt must contain text.")
    engine: IrisEngine = ctx.request_context.lifespan_context
    return await to_thread.run_sync(render, engine, {
        "prompt": prompt.strip(), "negative_prompt": negative_prompt,
        "width": width, "height": height, "seed": seed,
        "num_inference_steps": steps, "guidance_scale": guidance, "output_ext": "png",
    })


def render(engine, sample):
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
    output = STATE / "generated" / f"iris-{uuid4().hex}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(png.content)
    return [
        TextContent(type="text", text=json.dumps({
            "path": str(output), "seed": result.get("seed", sample["seed"]),
            "width": sample["width"], "height": sample["height"],
        })),
        Image(data=png.content, format="png").to_image_content(),
    ]


if __name__ == "__main__":
    mcp.run(transport="stdio")
