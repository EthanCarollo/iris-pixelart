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
        'id': 'red_knight',
        'kind': 'positive',
        'label': 'Chevalier rouge (bouclier)',
        'prompt': 'A pixel art sprite of a small red knight holding a wooden shield, facing forward on a white background.',
    },
    {
        'id': 'green_knight',
        'kind': 'positive',
        'label': 'Chevalier vert (bouclier)',
        'prompt': 'A pixel art sprite of a small green knight holding a wooden shield, facing forward on a white background.',
    },
    {
        'id': 'yellow_knight',
        'kind': 'positive',
        'label': 'Chevalier jaune (bouclier)',
        'prompt': 'A pixel art sprite of a small yellow knight holding a wooden shield, facing forward on a white background.',
    },
    {
        'id': 'purple_knight',
        'kind': 'positive',
        'label': 'Chevalier violet (bouclier)',
        'prompt': 'A pixel art sprite of a small purple knight holding a wooden shield, facing forward on a white background.',
    },
    {
        'id': 'black_knight',
        'kind': 'positive',
        'label': 'Chevalier noir (bouclier)',
        'prompt': 'A pixel art sprite of a small black knight holding a wooden shield, facing forward on a white background.',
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
        'id': 'golden_sword',
        'kind': 'positive',
        'label': 'Épée dorée',
        'prompt': 'A gleaming golden broadsword with a sapphire pommel, pixel art RPG weapon icon, centered on a plain white background.',
    },
    {
        'id': 'oak_tree',
        'kind': 'positive',
        'label': 'Chêne RPG',
        'prompt': 'A lush green oak tree with a thick brown trunk, top-down RPG pixel art sprite, centered on a plain white background.',
    },
    {
        'id': 'skeleton_warrior',
        'kind': 'positive',
        'label': 'Guerrier squelette',
        'prompt': 'A small skeleton warrior holding a rusty sword, pixel art dungeon enemy sprite, centered on a plain white background.',
    },
    {
        'id': 'cyber_drone',
        'kind': 'positive',
        'label': 'Drone sci-fi',
        'prompt': 'A small hovering sci-fi security drone with a glowing cyan eye, pixel art sprite, centered on a plain white background.',
    },
    {
        'id': 'stone_castle',
        'kind': 'positive',
        'label': 'Tour de château',
        'prompt': 'A tiny medieval stone castle tower with a red banner on top, pixel art map icon, centered on a plain white background.',
    },
    {
        'id': 'campfire',
        'kind': 'positive',
        'label': 'Feu de camp',
        'prompt': 'A cozy pixel art campfire with glowing orange flames and wooden logs, centered on a plain white background.',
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
    {
        'id': 'neg_realistic',
        'kind': 'negative',
        'label': '3D / réaliste / flou',
        'prompt': '3d render, realistic, photograph, blurry, text, watermark, smooth gradient',
    },
]


def main():
    out_dir = TEST_DIR / 'preprompts'
    out_dir.mkdir(parents=True, exist_ok=True)
    force = '--force' in sys.argv[1:]

    existing_manifest = {}
    manifest_path = out_dir / 'manifest.json'
    if manifest_path.is_file() and not force:
        for entry in json.loads(manifest_path.read_text(encoding='utf8')):
            existing_manifest[entry['id']] = entry

    missing = [
        item for item in PREPROMPTS
        if force or not (out_dir / f"{item['id']}.safetensors").is_file()
        or existing_manifest.get(item['id'], {}).get('prompt') != item['prompt']
    ]

    manifest = []
    if not missing:
        for item in PREPROMPTS:
            manifest.append(existing_manifest[item['id']])
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
        print('All preprompts already up to date.')
        return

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

        missing_ids = {item['id'] for item in missing}
        with torch.no_grad():
            for item in PREPROMPTS:
                filename = f"{item['id']}.safetensors"
                if item['id'] not in missing_ids:
                    manifest.append(existing_manifest[item['id']])
                    continue
                embeds, mask = encoder(text_encoder, [item['prompt']], dtype=torch.bfloat16)
                save_file(
                    {
                        'text_embeds': embeds.cpu().contiguous(),
                        'attention_mask': mask.cpu().contiguous(),
                    },
                    str(out_dir / filename),
                )
                entry = {
                    **item,
                    'file': filename,
                    'embeds_shape': list(embeds.shape),
                    'mask_shape': list(mask.shape),
                    'dtype': 'bfloat16',
                }
                manifest.append(entry)
                print(f"Saved {filename}: embeds={tuple(embeds.shape)} mask={tuple(mask.shape)}")

        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
            encoding='utf8',
        )
        print(f"Wrote manifest with {len(manifest)} preprompts to {manifest_path}")


if __name__ == '__main__':
    main()
