"""Pure path and model-config helpers for Iris3B FP8 without MCP dependencies."""
import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parent
SOFTWARE_ROOT = ROOT / 'software'
STATE = SOFTWARE_ROOT / '.local'
DATA_HOME = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share')
MODEL_HOME = DATA_HOME / 'iris-pixelart' / 'models'

DEFAULT_LORA_REPO = 'ethanzxv/Sharm-Iris-PixelArt-V1-20261130'
DEFAULT_LORA_FILE = 'adapter_model.safetensors'


def local_path(value) -> Path:
    return Path(os.path.abspath(SOFTWARE_ROOT / Path(value).expanduser()))


def config_path(name: str, default) -> Path:
    return local_path(os.environ.get(name) or default)


def require_files(directory: Path, *names: str):
    for name in names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f'Required file is missing: {path}')


def build_iris_model_config(staging: Path, use_lora: bool = True, require_text_encoder: bool = False) -> dict:
    """Build the Iris3B FP8 model config with optional Pixel Art LoRA."""
    load_dotenv(SOFTWARE_ROOT / '.env', override=False)

    legacy_iris = STATE / 'models' / 'iris-3b'
    iris_default = legacy_iris if (legacy_iris / 'config.yaml').is_file() else MODEL_HOME / 'iris-3b'
    iris = config_path('IRIS_MODEL_DIR', iris_default)
    require_files(iris, 'config.yaml', 'model.safetensors')
    config = yaml.safe_load((iris / 'config.yaml').read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('The Iris config.yaml must contain a mapping.')

    text_encoder = config.get('text_encoder') or {}
    if not isinstance(text_encoder, dict):
        raise ValueError('text_encoder in the Iris config.yaml must contain a mapping.')
    configured_encoder = text_encoder.get('pretrained')
    if override := os.environ.get('IRIS_TEXT_ENCODER_DIR'):
        encoder = local_path(override)
    else:
        configured_path = iris / Path(configured_encoder).expanduser() if configured_encoder else None
        if configured_path and (configured_path / 'config.json').is_file():
            encoder = Path(os.path.abspath(configured_path))
        else:
            encoder = MODEL_HOME / 'qwen3-vl-4b'

    if require_text_encoder:
        require_files(encoder, 'config.json', 'tokenizer.json')
        index = encoder / 'model.safetensors.index.json'
        if index.is_file():
            shards = set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
            require_files(encoder, *sorted(shards))
        elif not any(path.is_file() for path in encoder.glob('*.safetensors')):
            raise FileNotFoundError(f'Local text encoder safetensors are missing: {encoder}')

    offload = float(os.environ.get('IRIS_OFFLOAD', '0.0'))
    if not 0 <= offload <= 1:
        raise ValueError('IRIS_OFFLOAD must be between 0 and 1.')

    model = {
        'arch': 'iris3b',
        'name_or_path': str(iris),
        'te_name_or_path': str(encoder),
        'dtype': 'bf16',
        'quantize': True,
        'qtype': 'qfloat8',
        'te_dtype': 'bf16',
        'quantize_te': False,
        'low_vram': True,
        'layer_offloading': offload > 0,
        'layer_offloading_transformer_percent': offload,
        'layer_offloading_text_encoder_percent': offload,
    }

    if use_lora:
        lora_env = os.environ.get('IRIS_LORA_PATH')
        if lora_env:
            lora = local_path(lora_env)
        else:
            lora = Path(hf_hub_download(DEFAULT_LORA_REPO, DEFAULT_LORA_FILE))
        if lora.suffix != '.safetensors' or not lora.is_file():
            raise FileNotFoundError(f'Local LoRA safetensors file is missing: {lora}')
        model.update(lora_mode='hook', loras=[{'path': str(lora), 'strength': 1.0}])

    if configured_encoder != str(encoder):
        staging.mkdir(parents=True, exist_ok=True)
        config['text_encoder'] = text_encoder
        text_encoder['pretrained'] = str(encoder)
        (staging / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        link = staging / 'model.safetensors'
        target = iris / 'model.safetensors'
        if not link.is_symlink() or link.resolve() != target.resolve():
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(target)
        model['name_or_path'] = str(staging)

    return model
