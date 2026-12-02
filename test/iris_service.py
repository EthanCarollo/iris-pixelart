"""Persistent Iris-3B FP8 inference engine service for the local test UI."""
import json
import os
import struct
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import quote
from uuid import uuid4

import httpx
import numpy as np
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'software') not in sys.path:
    sys.path.insert(0, str(ROOT / 'software'))

from iris_mcp import DATA_HOME, STATE, apply_palette, config_path, model_config, require_files  # noqa: E402

DEFAULT_LORA_REPO = 'ethanzxv/Sharm-Iris-PixelArt-V1-20261130'
DEFAULT_LORA_FILE = 'adapter_model.safetensors'


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value), encoding='utf8')
    temporary.replace(path)


def write_preview(header: dict, payload: bytes, request: dict, preview_path: Path):
    shape = header.get('shape')
    if header.get('layout') != 'BCHW' or not shape or len(shape) != 4:
        return
    batch, channels, height, width = shape
    if batch != 1 or channels != 3 or (width, height) != (request['width'], request['height']):
        return
    pixels = np.frombuffer(payload, dtype=np.dtype(header['dtype'])).reshape(shape)[0]
    pixels = np.nan_to_num(pixels.transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=-1.0)
    pixels = np.rint((np.clip(pixels, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
    image = Image.fromarray(pixels, 'RGB')
    if request.get('palette'):
        from palette import apply_palette as apply_local_palette
        image = apply_local_palette(image, request['palette'])
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    temporary = preview_path.with_suffix('.tmp')
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(preview_path)


class FrameReader:
    """Read AI Toolkit's length-prefixed frames from arbitrary HTTP chunks."""

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.buffer = bytearray()
        self.eof = False

    def fill(self, count):
        while len(self.buffer) < count and not self.eof:
            try:
                chunk = next(self.chunks)
            except StopIteration:
                self.eof = True
                break
            if chunk:
                self.buffer.extend(chunk)
        return len(self.buffer) >= count

    def take(self, count):
        value = bytes(self.buffer[:count])
        del self.buffer[:count]
        return value

    def read(self):
        if not self.fill(4):
            if self.buffer:
                raise EOFError('Truncated AI Toolkit frame length.')
            return None
        (header_size,) = struct.unpack('<I', self.take(4))
        if not self.fill(header_size + 8):
            raise EOFError('Truncated AI Toolkit frame header.')
        header = json.loads(self.take(header_size).decode('utf8'))
        (payload_size,) = struct.unpack('<Q', self.take(8))
        if not self.fill(payload_size):
            raise EOFError('Truncated AI Toolkit frame payload.')
        return header, self.take(payload_size)

    def __iter__(self):
        while (frame := self.read()) is not None:
            yield frame


def build_iris_model_config(staging: Path, use_lora: bool = True) -> dict:
    """Build the Iris3B FP8 model config with optional Pixel Art LoRA."""
    load_dotenv(ROOT / 'software' / '.env', override=False)
    previous_lora = os.environ.get('IRIS_LORA_PATH')
    try:
        if use_lora:
            if not os.environ.get('IRIS_LORA_PATH'):
                os.environ['IRIS_LORA_PATH'] = hf_hub_download(DEFAULT_LORA_REPO, DEFAULT_LORA_FILE)
        else:
            os.environ['IRIS_LORA_PATH'] = ''
        model = model_config(staging)
    finally:
        if previous_lora is None:
            os.environ.pop('IRIS_LORA_PATH', None)
        else:
            os.environ['IRIS_LORA_PATH'] = previous_lora

    # Use FP8 (qfloat8 / float8 with layer offloading) for the Iris3B transformer
    # while keeping the text encoder in BF16.
    model['quantize'] = True
    model['qtype'] = 'qfloat8'
    if not use_lora:
        model.pop('loras', None)
        model.pop('lora_mode', None)
    return model


def build_sample_payload(request: dict) -> dict:
    sample = {
        'prompt': request['prompt'].strip(),
        'negative_prompt': request.get('negative_prompt', ''),
        'width': request['width'],
        'height': request['height'],
        'seed': request['seed'],
        'num_inference_steps': request['steps'],
        'guidance_scale': request['guidance'],
        'output_ext': 'png',
    }
    palette = request.get('palette')
    if palette and len(palette) <= 16:
        sample['prompt'] += '\nUse this limited color palette: ' + ', '.join(palette) + '.'
    return sample


def run_iris_generation(
    client: httpx.Client,
    url: str,
    headers: dict,
    model: dict,
    request: dict,
    output: Path,
    progress_path: Path,
    preview_path: Path,
):
    """Stream one Iris3B generation request and save the final PNG."""
    sample = build_sample_payload(request)
    palette = request.get('palette')
    with client.stream(
        'POST', url + '/generate', headers=headers,
        json={'model': model, 'sample': sample,
              'stream': {'latents': 'raw', 'every_n_steps': 1, 'max_frames': 1}},
        timeout=3600,
    ) as response:
        response.raise_for_status()
        result = None
        completed = False
        current_step = 0
        current_total = request['steps']
        for header, payload in FrameReader(response.iter_bytes()):
            frame_type = header.get('type')
            if frame_type == 'progress':
                current_step = header.get('step', current_step)
                current_total = header.get('total') or current_total
                write_json(progress_path, {
                    'step': current_step,
                    'total': current_total,
                    'message': f'Débruitage {current_step}/{current_total}',
                })
            elif frame_type == 'status':
                write_json(progress_path, {
                    'step': current_step,
                    'total': current_total,
                    'message': header.get('message', 'Génération en cours…'),
                })
            elif frame_type == 'latent':
                write_preview(header, payload, request, preview_path)
            elif frame_type == 'result':
                result = header
            elif frame_type == 'error':
                raise RuntimeError(header.get('message') or 'Iris generation failed.')
            elif frame_type == 'end':
                completed = header.get('status') == 'done'

    if not completed or result is None:
        raise RuntimeError('AI Toolkit did not produce an image.')
    name = result.get('relpath') or Path(result['path']).name
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise RuntimeError('Unexpected output path from AI Toolkit.')
    image_response = client.get(url + '/outputs/' + quote(name, safe='/'), headers=headers, timeout=60)
    image_response.raise_for_status()
    if not image_response.content.startswith(b'\x89PNG\r\n\x1a\n'):
        raise RuntimeError('AI Toolkit output is not a PNG.')
    with Image.open(BytesIO(image_response.content)) as source:
        image = source.convert('RGB')
        if image.size != (request['width'], request['height']):
            raise RuntimeError(f'AI Toolkit returned {image.size}, expected {(request["width"], request["height"])}.')
    if palette:
        mapped_bytes = apply_palette(image_response.content, palette)[0]
        with Image.open(BytesIO(mapped_bytes)) as mapped:
            mapped.save(output, format='PNG')
    else:
        output.write_bytes(image_response.content)


class PersistentIrisService:
    """Keep the AI Toolkit InferenceEngine alive with Iris3B FP8 preloaded."""

    def __init__(self):
        self._lock = threading.Lock()
        self._client = httpx.Client(trust_env=False)
        self._temp_dir: TemporaryDirectory | None = None
        self._process: subprocess.Popen | None = None
        self._endpoint: tuple[str, dict[str, str]] | None = None
        self._preload_thread: threading.Thread | None = None
        self._status = 'unloaded'
        self._message = ''

    def get_status(self) -> dict:
        return {'status': self._status, 'message': self._message}

    def preload_async(self):
        with self._lock:
            if self._status in ('loading', 'ready') and self._process and self._process.poll() is None:
                return
            self._status = 'loading'
            self._message = 'Chargement d’Iris3B FP8 au démarrage…'
            self._preload_thread = threading.Thread(target=self._preload_worker, daemon=True)
            self._preload_thread.start()

    def _preload_worker(self):
        with self._lock:
            try:
                self._start_and_wait_locked()
                self._status = 'ready'
                self._message = 'Iris3B FP8 prêt.'
            except Exception as exc:
                self._status = 'error'
                self._message = str(exc)

    def _start_and_wait_locked(self):
        if self._process is not None and self._process.poll() is None and self._endpoint is not None:
            return
        self._stop_process_locked()
        self._temp_dir = TemporaryDirectory(prefix='iris-ui-')
        staging = Path(self._temp_dir.name) / 'iris-3b'
        default_model = build_iris_model_config(staging, use_lora=True)

        toolkit = config_path('IRIS_AI_TOOLKIT_DIR', DATA_HOME / 'iris-pixelart/ai-toolkit')
        python = config_path('IRIS_ENGINE_PYTHON', toolkit / 'venv/bin/python')
        require_files(toolkit, 'run.py', 'extensions_built_in/inference_engine/README.md')
        require_files(python.parent, python.name)

        job = STATE / 'runs' / uuid4().hex
        job.mkdir(parents=True, mode=0o700)
        config = job / 'engine-config.json'
        config.write_text(json.dumps({
            'job': 'extension',
            'config': {'name': 'iris_ui', 'process': [{
                'type': 'InferenceEngine', 'device': 'cuda:0',
                'engine': {
                    'job_folder': str(job),
                    'default_model': default_model,
                },
            }]},
        }), encoding='utf-8')
        log = job / 'engine.log'
        with log.open('wb') as stream:
            self._process = subprocess.Popen(
                [str(python), str(toolkit / 'run.py'), str(config)],
                cwd=toolkit,
                env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'},
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )

        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and self._process.poll() is None:
                try:
                    endpoint = json.loads((job / 'engine.json').read_bytes())
                    port = int(endpoint['port'])
                    token = endpoint['token']
                    if endpoint['host'] != '127.0.0.1' or not 0 < port < 65536 or not token:
                        raise RuntimeError('AI Toolkit must provide an authenticated loopback endpoint.')
                    url = f'http://127.0.0.1:{port}'
                    health = self._client.get(url + '/health', timeout=2)
                    if health.is_success:
                        data = health.json()
                        if data.get('ok') is True and (data.get('active') or {}).get('arch') == 'iris3b':
                            self._endpoint = (url, {'X-Engine-Token': token})
                            return
                except (FileNotFoundError, ValueError, httpx.TransportError):
                    pass
                time.sleep(0.5)
            raise RuntimeError(f'AI Toolkit did not finish loading Iris3B FP8. See {log}')
        except BaseException:
            self._stop_process_locked()
            raise

    def generate(self, request: dict, output: Path, progress_path: Path, preview_path: Path):
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(progress_path, {'step': 0, 'total': request['steps'], 'message': 'Préparation d’Iris3B FP8…'})
        with self._lock:
            if self._process is None or self._process.poll() is not None or self._endpoint is None:
                self._status = 'loading'
                self._message = 'Chargement d’Iris3B FP8…'
                self._start_and_wait_locked()
                self._status = 'ready'
                self._message = 'Iris3B FP8 prêt.'
            assert self._temp_dir is not None
            assert self._endpoint is not None
            staging = Path(self._temp_dir.name) / 'iris-3b'
            model = build_iris_model_config(staging, use_lora=request.get('use_lora', True))
            url, headers = self._endpoint
            run_iris_generation(self._client, url, headers, model, request, output, progress_path, preview_path)

    def _stop_process_locked(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None
        self._endpoint = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def stop(self):
        with self._lock:
            self._stop_process_locked()
            self._status = 'unloaded'
            self._message = ''

    def close(self):
        self.stop()
        self._client.close()
