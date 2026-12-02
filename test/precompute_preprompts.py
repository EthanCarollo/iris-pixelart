"""Pre-encode curated Iris3B prompts into safetensors embeddings so the UI can run without loading the text encoder."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parent
sys.path.insert(0, str(TEST_DIR))
sys.path.insert(0, str(ROOT / 'software'))

from iris_paths import DATA_HOME, build_iris_model_config, config_path  # noqa: E402

TOOLKIT = config_path('IRIS_AI_TOOLKIT_DIR', DATA_HOME / 'iris-pixelart/ai-toolkit')
sys.path.insert(0, str(TOOLKIT))

from extensions_built_in.diffusion_models.iris3b.iris3b import Iris3BModel  # noqa: E402
from extensions_built_in.diffusion_models.iris3b.src.text_encoder import IrisPromptEncoder  # noqa: E402
from toolkit.config_modules import ModelConfig  # noqa: E402

PREPROMPTS = [
    {
        'id': 'blue_knight',
        'kind': 'positive',
        'label': 'Chevalier bleu (bouclier)',
        'prompt': 'A pixel art sprite of a small blue knight holding a wooden shield, facing forward on a white background.',
    },
    {
        'id': 'red_mushroom',
        'kind': 'positive',
        'label': 'Champignon rouge',
        'prompt': 'A small red mushroom with four white spots and a cream stem, simple pixel art sprite, centered on a plain white background.',
    },
    {
        'id': 'frog_wizard',
        'kind': 'positive',
        'label': 'Mage grenouille',
        'prompt': 'A small green frog wizard holding a wooden staff, full body pixel art sprite, centered on a plain white background.',
    },
    {
        'id': 'fire_slime',
        'kind': 'positive',
        'label': 'Slime de feu',
        'prompt': 'A cute orange fire slime pixel art sprite with glowing yellow eyes, centered on a plain white background.',
    },
    {
        'id': 'treasure_chest',
        'kind': 'positive',
        'label': 'Coffre au trésor',
        'prompt': 'A wooden and gold pixel art treasure chest, isometric game icon, centered on a plain white background.',
    },
    {
        'id': 'health_potion',
        'kind': 'positive',
        'label': 'Potion de soin',
        'prompt': 'A glowing red glass health potion bottle with a cork stopper, pixel art RPG item icon, centered on a plain white background.',
    },
    {
        'id': 'neg_empty',
        'kind': 'negative',
        'label': 'Vide (défaut)',
        'prompt': '',
    },
    {
        'id': 'neg_blurry',
        'kind': 'negative',
        'label': 'Flou / texte / watermark',
        'prompt': 'blurry, text, watermark',
    },
]


def main():
    out_dir = TEST_DIR / 'preprompts'
    out_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix='iris-precompute-') as tmp:
        cfg = build_iris_model_config(Path(tmp) / 'iris-3b', use_lora=False, require_text_encoder=True)
        arch = cfg.pop('arch')
        cfg.pop('loras', None)
        cfg.pop('lora_mode', None)
        mc = ModelConfig(arch=arch, **cfg)
        device = 'cpu'
        holder = Iris3BModel(device=device, model_config=mc, dtype='bf16')
        tokenizer, text_encoder = holder._load_text_encoder()
        encoder = IrisPromptEncoder(
            tokenizer, text_len=holder.text_len, hidden_layers=holder.text_hidden_layers
        )

        manifest = []
        with torch.no_grad():
            for item in PREPROMPTS:
                embeds, mask = encoder(text_encoder, [item['prompt']], dtype=torch.bfloat16)
                filename = f"{item['id']}.safetensors"
                save_file(
                    {
                        'text_embeds': embeds.cpu().contiguous(),
                        'attention_mask': mask.cpu().contiguous(),
                    },
                    str(out_dir / filename),
                )
                entry = {**item, 'file': filename}
                manifest.append(entry)
                print(f"Saved {filename}: embeds={tuple(embeds.shape)} mask={tuple(mask.shape)}")

        (out_dir / 'manifest.json').write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
            encoding='utf8',
        )
        print(f"Wrote manifest with {len(manifest)} preprompts to {out_dir / 'manifest.json'}")


if __name__ == '__main__':
    main()
