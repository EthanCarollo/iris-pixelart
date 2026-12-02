"""Local-only web UI for the Iris and Qwen pixel-art adapters."""
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from iris_service import GenerationCancelledError, PersistentIrisService

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'outputs'
OUTPUT.mkdir(exist_ok=True)
iris_service = PersistentIrisService()
active_subprocesses: dict[str, subprocess.Popen] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    iris_service.preload_async()
    try:
        yield
    finally:
        iris_service.close()


app = FastAPI(title='Sharm Pixel Art Lab', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=HERE / 'static'), name='static')
lock = threading.Lock()
jobs = {}

class Request(BaseModel):
    model: str
    prompt: str = Field(min_length=1, max_length=3000)
    negative_prompt: str = Field(default='', max_length=3000)
    width: int = Field(default=96, ge=32, le=512)
    height: int = Field(default=96, ge=32, le=512)
    seed: int = Field(default=42, ge=0, le=2147483647)
    steps: int = Field(default=20, ge=1, le=100)
    guidance: float = Field(default=3.0, ge=0, le=12)
    use_lora: bool = True
    compare_lora: bool = False
    palette: list[str] | None = None

    @field_validator('palette')
    @classmethod
    def validate_palette(cls, colors):
        if colors is None:
            return None
        if not 1 <= len(colors) <= 256:
            raise ValueError('A palette must contain between 1 and 256 colors.')
        normalized = []
        for color in colors:
            color = color.strip()
            if not re.fullmatch(r'#[0-9A-Fa-f]{6}', color):
                raise ValueError(f'Invalid palette color {color!r}; use #RRGGBB.')
            color = color.upper()
            if color not in normalized:
                normalized.append(color)
        return normalized

    @model_validator(mode='after')
    def validate_request(self):
        if self.model not in ('iris', 'qwen'):
            raise ValueError('Choose Iris or Qwen.')
        if not self.prompt.strip():
            raise ValueError('Enter a prompt.')
        multiple = 32 if self.model == 'qwen' else 16
        if self.model == 'iris' and (self.width < 64 or self.height < 64):
            raise ValueError('Iris3B requires width and height of at least 64 pixels.')
        if self.width % multiple or self.height % multiple:
            raise ValueError(f'Width and height must be multiples of {multiple} for this model.')
        return self

@app.get('/')
def index():
    return FileResponse(HERE / 'static/index.html')

@app.get('/api/status')
def get_status():
    return iris_service.get_status()

@app.get('/api/preprompts')
def get_preprompts():
    manifest_path = HERE / 'preprompts' / 'manifest.json'
    if not manifest_path.is_file():
        return {'positive': [], 'negative': []}
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    return {
        'positive': [
            {'id': item['id'], 'label': item['label'], 'prompt': item['prompt']}
            for item in manifest if item.get('kind') == 'positive'
        ],
        'negative': [
            {'id': item['id'], 'label': item['label'], 'prompt': item['prompt']}
            for item in manifest if item.get('kind') == 'negative'
        ],
    }

@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, 'Job not found.')
    result = dict(jobs[job_id])
    progress_path = OUTPUT / f'{job_id}.progress.json'
    preview_path = OUTPUT / f'{job_id}.preview.png'
    if result['status'] == 'running' and progress_path.is_file():
        try:
            result.update(json.loads(progress_path.read_text(encoding='utf8')))
        except (OSError, json.JSONDecodeError):
            pass
    if result['status'] == 'running' and preview_path.is_file():
        version = f"{result.get('current_variant', 'single')}-{result.get('step', preview_path.stat().st_mtime_ns)}"
        result['preview_url'] = f'/api/previews/{job_id}?v={version}'
    return result

@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, 'Job not found.')
    job = jobs[job_id]
    if job.get('status') in ('queued', 'running'):
        job['cancel_requested'] = True
        iris_service.cancel()
        proc = active_subprocesses.get(job_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
    return {'ok': True}


@app.get('/api/previews/{job_id}')
def get_preview(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, 'Preview not found.')
    preview = OUTPUT / f'{job_id}.preview.png'
    if not preview.is_file():
        raise HTTPException(404, 'Preview not found.')
    return FileResponse(preview, media_type='image/png', headers={'Cache-Control': 'no-store'})

@app.get('/api/images/{job_id}')
def get_image(job_id: str):
    if job_id not in jobs or jobs[job_id]['status'] != 'done':
        raise HTTPException(404, 'Image not found.')
    return FileResponse(OUTPUT / f'{job_id}.png', media_type='image/png')

@app.get('/api/images/{job_id}/{variant}')
def get_comparison_image(job_id: str, variant: str):
    if job_id not in jobs or variant not in ('base', 'lora'):
        raise HTTPException(404, 'Image not found.')
    image = OUTPUT / f'{job_id}-{variant}.png'
    if not image.is_file():
        raise HTTPException(404, 'Image not found.')
    return FileResponse(image, media_type='image/png')

def execute(job_id: str, request: Request):
    progress = OUTPUT / f'{job_id}.progress.json'
    preview = OUTPUT / f'{job_id}.preview.png'
    try:
        jobs[job_id] = {
            'status': 'running',
            'message': 'Chargement du modèle… Le premier lancement peut télécharger des poids.',
            'images': [],
        }
        with TemporaryDirectory(prefix='sharm-test-') as tmp:
            variants = [('base', False), ('lora', True)] if request.compare_lora else [('single', request.use_lora)]
            comparison_images = []
            if request.model == 'qwen':
                iris_service.stop()
                default_python = HERE / '.venv-qwen' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
                python = os.environ.get('QWEN_PYTHON', str(default_python))
                worker = HERE / 'qwen_worker.py'
                if not Path(python).is_file():
                    raise RuntimeError(f'Python environment not found: {python}. Follow the setup instructions in test/README.md.')
            for variant, use_lora in variants:
                variant_request = request.model_copy(update={'use_lora': use_lora, 'compare_lora': False})
                image = OUTPUT / (f'{job_id}-{variant}.png' if request.compare_lora else f'{job_id}.png')
                progress.unlink(missing_ok=True)
                preview.unlink(missing_ok=True)
                jobs[job_id].update(
                    current_variant=variant,
                    message=('Génération sans LoRA…' if variant == 'base' else 'Génération avec LoRA…')
                    if request.compare_lora else 'Génération en cours…',
                )
                if jobs[job_id].get('cancel_requested'):
                    raise GenerationCancelledError('Génération arrêtée.')
                if request.model == 'iris':
                    iris_service.generate(variant_request.model_dump(), image, progress, preview)
                else:
                    spec = Path(tmp) / f'{variant}-request.json'
                    spec.write_text(variant_request.model_dump_json(), encoding='utf8')
                    proc = subprocess.Popen(
                        [python, str(worker), str(spec), str(image)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=os.environ.copy(),
                    )
                    active_subprocesses[job_id] = proc
                    try:
                        stdout, stderr = proc.communicate(timeout=3600)
                    finally:
                        active_subprocesses.pop(job_id, None)
                    if jobs[job_id].get('cancel_requested'):
                        raise GenerationCancelledError('Génération arrêtée.')
                    if proc.returncode:
                        raise RuntimeError((stderr or stdout)[-3500:])
                if not image.is_file() or image.stat().st_size == 0:
                    raise RuntimeError('Generation completed without an output image.')
                if request.compare_lora:
                    comparison_images.append({
                        'variant': variant,
                        'label': 'Sans LoRA · modèle de base' if variant == 'base' else 'Avec LoRA Pixel Art',
                        'image_url': f'/api/images/{job_id}/{variant}',
                    })
                    jobs[job_id]['images'] = list(comparison_images)
        if request.compare_lora:
            jobs[job_id] = {
                'status': 'done', 'images': comparison_images,
                'request': request.model_dump(),
            }
        else:
            jobs[job_id] = {
                'status': 'done', 'image_url': f'/api/images/{job_id}',
                'request': request.model_dump(),
            }
    except GenerationCancelledError as exc:
        jobs[job_id] = {**jobs.get(job_id, {}), 'status': 'cancelled', 'message': str(exc)}
    except Exception as exc:
        if jobs.get(job_id, {}).get('cancel_requested'):
            jobs[job_id] = {**jobs.get(job_id, {}), 'status': 'cancelled', 'message': 'Génération arrêtée.'}
        else:
            jobs[job_id] = {**jobs.get(job_id, {}), 'status': 'error', 'message': str(exc)}
    finally:
        progress.unlink(missing_ok=True)
        preview.unlink(missing_ok=True)
        lock.release()

@app.post('/api/generate', status_code=202)
def generate(request: Request):
    if not lock.acquire(blocking=False):
        raise HTTPException(409, 'A generation is already running. Please wait.')
    job_id = uuid.uuid4().hex
    jobs[job_id] = {'status':'queued'}
    try:
        threading.Thread(target=execute, args=(job_id, request), daemon=True).start()
    except BaseException:
        lock.release()
        raise
    return {'id':job_id}
