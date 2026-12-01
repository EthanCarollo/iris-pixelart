"""Load Qwen-Image-2.1 and the published pixel-art LoRA in an isolated process."""
import json
import os
import sys
from pathlib import Path
import psutil
from palette import apply_palette

request = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
output = Path(sys.argv[2])
memory = psutil.virtual_memory()
swap = psutil.swap_memory()
available = memory.available + swap.free
if available < 36 * 1024**3 and os.environ.get('QWEN_ALLOW_LOW_MEMORY') != '1':
    raise RuntimeError(
        f'Qwen BF16 needs substantial system memory (about 36 GiB available RAM + swap recommended); '
        f'only {available / 1024**3:.1f} GiB is currently available. Increase the WSL memory/swap '
        'allocation or use a machine with more memory. Set QWEN_ALLOW_LOW_MEMORY=1 to try anyway.'
    )
import torch
from diffusers import QwenImage21Pipeline
if not torch.cuda.is_available():
    raise RuntimeError('A CUDA-capable NVIDIA GPU is required for Qwen inference.')
repo = os.environ.get('QWEN_BASE_MODEL', 'Qwen/Qwen-Image-2.1')
adapter = os.environ.get('QWEN_LORA', 'ethanzxv/Sharm-QwenImage2.1-PixelArt-V2-20261130')
pipe = QwenImage21Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
if request.get('use_lora', True):
    pipe.load_lora_weights(adapter, weight_name='pytorch_lora_weights.safetensors')
offload = os.environ.get('QWEN_OFFLOAD', 'sequential')
if offload == 'sequential':
    pipe.enable_sequential_cpu_offload()
elif offload == 'model':
    pipe.enable_model_cpu_offload()
elif offload == 'none':
    pipe.to('cuda')
else:
    raise ValueError('QWEN_OFFLOAD must be sequential, model or none.')
with torch.inference_mode():
    image = pipe(prompt=request['prompt'], negative_prompt=request['negative_prompt'],
                 true_cfg_scale=request['guidance'], width=request['width'], height=request['height'],
                 num_inference_steps=request['steps'], generator=torch.Generator('cuda').manual_seed(request['seed'])).images[0]
if request.get('palette'):
    image = apply_palette(image, request['palette'])
image.save(output)
