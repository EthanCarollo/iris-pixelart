"""Stream Iris-3B denoising previews and save the final PNG."""
import json
import os
import struct
import sys
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'software'))

request = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
output = Path(sys.argv[2])
progress_path = Path(sys.argv[3])
preview_path = Path(sys.argv[4])


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value), encoding='utf8')
    temporary.replace(path)


def write_preview(header, payload):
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
        from palette import apply_palette
        image = apply_palette(image, request['palette'])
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


def main():
    # Read software/.env for the configured local adapter, while leaving a blank
    # environment value when base-only mode is selected so dotenv cannot restore it.
    load_dotenv(ROOT / 'software' / '.env', override=False)
    if request.get('use_lora', True):
        if not os.environ.get('IRIS_LORA_PATH'):
            os.environ['IRIS_LORA_PATH'] = hf_hub_download(
                'ethanzxv/Sharm-Iris-PixelArt-V1-20261130', 'adapter_model.safetensors')
    else:
        os.environ['IRIS_LORA_PATH'] = ''

    from iris_mcp import IrisEngine, apply_palette

    sample = {
        'prompt': request['prompt'].strip(),
        'negative_prompt': request['negative_prompt'],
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

    progress_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(progress_path, {'step': 0, 'total': request['steps'], 'message': 'Chargement du modèle…'})
    with TemporaryDirectory(prefix='iris-test-') as temporary:
        engine = IrisEngine(Path(temporary) / 'iris-3b')
        try:
            with engine.connect() as (url, headers):
                with engine.client.stream(
                    'POST', url + '/generate', headers=headers,
                    json={'model': engine.model, 'sample': sample,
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
                            write_preview(header, payload)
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
            image_response = engine.client.get(
                url + '/outputs/' + quote(name, safe='/'), headers=headers, timeout=60)
            image_response.raise_for_status()
            if not image_response.content.startswith(b'\x89PNG\r\n\x1a\n'):
                raise RuntimeError('AI Toolkit output is not a PNG.')
            with Image.open(BytesIO(image_response.content)) as source:
                image = source.convert('RGB')
                if image.size != (request['width'], request['height']):
                    raise RuntimeError(f'AI Toolkit returned {image.size}, expected {(request["width"], request["height"])}.')
            if palette:
                image = apply_palette(image_response.content, palette)[0]
                with Image.open(BytesIO(image)) as mapped:
                    mapped.save(output, format='PNG')
            else:
                output.write_bytes(image_response.content)
        finally:
            engine.stop()
            engine.client.close()


if __name__ == '__main__':
    main()
