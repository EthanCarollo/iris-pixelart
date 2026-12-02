"""Lightweight persistent Iris3B FP8 server that skips loading the text encoder by default."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parent
sys.path.insert(0, str(TEST_DIR))
sys.path.insert(0, str(ROOT / 'software'))

from iris_paths import DATA_HOME, build_iris_model_config, config_path  # noqa: E402
from palette import apply_palette as apply_local_palette  # noqa: E402

TOOLKIT = config_path('IRIS_AI_TOOLKIT_DIR', DATA_HOME / 'iris-pixelart/ai-toolkit')
sys.path.insert(0, str(TOOLKIT))

from extensions_built_in.diffusion_models.iris3b.iris3b import Iris3BModel  # noqa: E402
from extensions_built_in.diffusion_models.iris3b.src.pipeline import Iris3BPipeline  # noqa: E402
from extensions_built_in.diffusion_models.iris3b.src.text_encoder import IrisPromptEncoder  # noqa: E402
from toolkit.inference_lora import InferenceLoRA, LoRAStack  # noqa: E402
from toolkit.config_modules import ModelConfig  # noqa: E402
from toolkit.data_transfer_object.data_loader import PromptEmbeds  # noqa: E402
from toolkit.models.FakeVAE import FakeVAE  # noqa: E402


class GenerationCancelled(Exception):
    pass


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value), encoding='utf8')
    temporary.replace(path)


def write_preview_tensor(x0: torch.Tensor, request: dict, preview_path: Path):
    pixels = x0[0].detach().float().cpu().numpy()
    pixels = np.nan_to_num(pixels.transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=-1.0)
    pixels = np.rint((np.clip(pixels, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
    image = Image.fromarray(pixels, 'RGB')
    if request.get('palette'):
        image = apply_local_palette(image, request['palette'])
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    temporary = preview_path.with_suffix('.tmp')
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(preview_path)


class IrisFP8Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.temp_dir = TemporaryDirectory(prefix='iris-fp8-')
        self.staging = Path(self.temp_dir.name) / 'iris-3b'
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.holder: Iris3BModel | None = None
        self.lora_stack: LoRAStack | None = None
        self.lora_path: str | None = None
        self.precomputed: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.cancel_event = threading.Event()
        self.ready = False
        self.error: str | None = None

    def load_preprompts(self):
        manifest_path = TEST_DIR / 'preprompts' / 'manifest.json'
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding='utf8'))
        for entry in manifest:
            file_path = TEST_DIR / 'preprompts' / entry['file']
            if not file_path.is_file():
                continue
            tensors = load_file(str(file_path), device='cpu')
            self.precomputed[entry['prompt']] = (tensors['text_embeds'], tensors['attention_mask'])

    def load_transformer_only(self):
        cfg = build_iris_model_config(self.staging, use_lora=True, require_text_encoder=False)
        loras = cfg.pop('loras', None) or []
        cfg.pop('lora_mode', None)
        if loras:
            self.lora_path = loras[0]['path']
        arch = cfg.pop('arch')
        mc = ModelConfig(arch=arch, **cfg)
        holder = Iris3BModel(device=self.device, model_config=mc, dtype='bf16')
        transformer = holder._load_transformer()

        vae = FakeVAE(scaling_factor=1.0)
        vae.to(holder.vae_device_torch, dtype=holder.vae_torch_dtype)
        holder.noise_scheduler = Iris3BModel.get_train_scheduler(holder.flow_shift, holder.num_train_timesteps)
        holder.vae = vae
        holder.text_encoder = None
        holder.tokenizer = None
        holder.prompt_encoder = None
        holder.model = transformer
        holder.pipeline = Iris3BPipeline(holder)
        self.holder = holder

        self._apply_lora(use_lora=True)
        self.load_preprompts()
        self.ready = True

    def _apply_lora(self, use_lora: bool):
        assert self.holder is not None
        specs = [{'path': self.lora_path, 'strength': 1.0}] if (use_lora and self.lora_path) else []
        wanted = LoRAStack(self.holder, 'hook')
        wanted.loras = [InferenceLoRA(s['path'], s['strength']) for s in specs]
        if self.lora_stack is not None and self.lora_stack.key() == wanted.key():
            return
        if self.lora_stack is not None:
            self.lora_stack.remove()
            self.lora_stack = None
        if specs:
            wanted.load(specs)
            wanted.apply()
        self.lora_stack = wanted

    def _ensure_text_encoder(self):
        assert self.holder is not None
        if self.holder.text_encoder is not None and self.holder.prompt_encoder is not None:
            return
        # Validate text encoder files only when a custom uncached prompt actually needs it.
        build_iris_model_config(self.staging, use_lora=False, require_text_encoder=True)
        tokenizer, text_encoder = self.holder._load_text_encoder()
        self.holder.tokenizer = tokenizer
        self.holder.text_encoder = text_encoder
        self.holder.prompt_encoder = IrisPromptEncoder(
            tokenizer, text_len=self.holder.text_len, hidden_layers=self.holder.text_hidden_layers
        )

    def _get_embeds(self, text: str) -> PromptEmbeds:
        if text in self.precomputed:
            embeds, mask = self.precomputed[text]
            pe = PromptEmbeds(embeds)
            pe.attention_mask = mask
            return pe

        assert self.holder is not None
        self._ensure_text_encoder()
        with torch.no_grad():
            embeds, mask = self.holder.prompt_encoder(
                self.holder.text_encoder, [text], dtype=self.holder.torch_dtype
            )
        embeds_cpu = embeds.cpu().contiguous()
        mask_cpu = mask.cpu().contiguous()
        self.precomputed[text] = (embeds_cpu, mask_cpu)
        pe = PromptEmbeds(embeds_cpu)
        pe.attention_mask = mask_cpu
        return pe

    def generate(self, request: dict):
        with self.lock:
            assert self.holder is not None
            output_path = Path(request['output_path'])
            progress_path = Path(request['progress_path'])
            preview_path = Path(request['preview_path'])
            progress_path.parent.mkdir(parents=True, exist_ok=True)

            self._apply_lora(use_lora=bool(request.get('use_lora', True)))

            raw_prompt = request['prompt'].strip()
            palette = request.get('palette')
            if palette and len(palette) <= 16 and raw_prompt not in self.precomputed:
                prompt_text = raw_prompt + '\nUse this limited color palette: ' + ', '.join(palette) + '.'
            else:
                prompt_text = raw_prompt
            neg_text = request.get('negative_prompt', '')

            needs_te = (prompt_text not in self.precomputed) or (neg_text not in self.precomputed)
            if needs_te:
                write_json(progress_path, {
                    'step': 0,
                    'total': request['steps'],
                    'message': 'Chargement du text encoder (prompt personnalisé)…',
                })

            cond_embeds = self._get_embeds(prompt_text)
            uncond_embeds = self._get_embeds(neg_text)

            if (
                not self.holder.model_config.layer_offloading
                and self.holder.model.device == torch.device('cpu')
                and self.device != 'cpu'
            ):
                self.holder.model.to(self.holder.device_torch)

            total_steps = int(request['steps'])
            write_json(progress_path, {
                'step': 0,
                'total': total_steps,
                'message': f'Débruitage 0/{total_steps}',
            })

            def emit_step(x0, step_idx, total):
                if self.cancel_event.is_set():
                    raise GenerationCancelled('Génération arrêtée par l’utilisateur.')
                step_num = int(step_idx) + 1
                write_json(progress_path, {
                    'step': step_num,
                    'total': int(total),
                    'message': f'Débruitage {step_num}/{int(total)}',
                })
                write_preview_tensor(x0, request, preview_path)

            self.cancel_event.clear()
            self.holder.sample_step_hook = True
            self.holder._emit_sample_step = emit_step
            try:
                generator = torch.Generator(device=self.holder.device_torch).manual_seed(int(request['seed']))
                mkw = self.holder.model_config.model_kwargs
                cfg_interval = mkw.get('cfg_interval', (0.0, 1.0))
                with torch.no_grad():
                    image = self.holder.pipeline(
                        conditional_embeds=cond_embeds,
                        unconditional_embeds=uncond_embeds,
                        height=int(request['height']),
                        width=int(request['width']),
                        num_inference_steps=total_steps,
                        guidance_scale=float(request['guidance']),
                        generator=generator,
                        order=int(mkw.get('sample_order', 2)),
                        cfg_interval=(float(cfg_interval[0]), float(cfg_interval[1])),
                    )[0]
            finally:
                self.holder.sample_step_hook = None
                self.holder._emit_sample_step = None

            if palette:
                image = apply_local_palette(image, palette)
            image.save(output_path, format='PNG')


def main():
    info_path = Path(sys.argv[1])
    engine = IrisFP8Engine()
    engine.load_transformer_only()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode('utf8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                self._send_json(200, {
                    'ok': True,
                    'ready': engine.ready,
                    'text_encoder_loaded': engine.holder is not None and engine.holder.text_encoder is not None,
                    'preprompts_count': len(engine.precomputed),
                })
                return
            self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            if self.path == '/cancel':
                engine.cancel_event.set()
                self._send_json(200, {'ok': True})
                return
            if self.path == '/generate':
                length = int(self.headers.get('Content-Length', '0'))
                payload = json.loads(self.rfile.read(length).decode('utf8'))
                try:
                    engine.generate(payload)
                    self._send_json(200, {'ok': True})
                except GenerationCancelled as exc:
                    self._send_json(499, {'ok': False, 'cancelled': True, 'error': str(exc)})
                except Exception as exc:
                    self._send_json(500, {'ok': False, 'error': str(exc)})
                return
            self._send_json(404, {'error': 'not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = server.server_address[1]
    info_path.write_text(json.dumps({'host': '127.0.0.1', 'port': port, 'pid': os.getpid()}), encoding='utf8')
    server.serve_forever()


if __name__ == '__main__':
    main()
