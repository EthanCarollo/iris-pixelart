"""Paired image–prompt CLIP comparison; evaluation never generates images."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def load_prompt_data(path):
    prompts = {}
    families = {}
    hard_negatives = {}
    with Path(path).open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key, prompt = row['prompt_id'], row['prompt']
            if not isinstance(key, str) or not key.strip() or key in prompts:
                raise ValueError(f'Identifiant de prompt vide ou dupliqué ligne {number}: {key!r}')
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'Prompt vide ligne {number}.')
            prompts[key] = prompt
            family = row.get('family') or key.partition('_')[0]
            if not isinstance(family, str) or not family.strip():
                raise ValueError(f'Famille de prompt invalide ligne {number}.')
            families[key] = family.strip()
            negatives = row.get('hard_negatives', row.get('hard_negative', []))
            if isinstance(negatives, str):
                negatives = [negatives]
            if not isinstance(negatives, list) or any(not isinstance(text, str) or not text.strip() for text in negatives):
                raise ValueError(f'Contre-prompts invalides ligne {number}.')
            if negatives:
                hard_negatives[key] = [text.strip() for text in negatives]
    if not prompts:
        raise ValueError('Aucun prompt.')
    unknown_negative_ids = set(hard_negatives) - set(prompts)
    if unknown_negative_ids:
        raise ValueError(f'Contre-prompts associés à des identifiants inconnus : {sorted(unknown_negative_ids)}')
    return prompts, families, hard_negatives


def load_prompts(path):
    return load_prompt_data(path)[0]


def load_prompt_families(path):
    return load_prompt_data(path)[1]


def load_hard_negatives(path):
    return load_prompt_data(path)[2]


def write_manifest_template(path, prompts, models, seeds):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} existe déjà : choisis un nouveau chemin pour ne pas écraser ton manifeste.')
    if len(set(models)) != len(models) or not models or any(not m or '/' in m or '\\' in m or m in {'.', '..'} for m in models):
        raise ValueError('Les noms de modèles doivent être uniques et utilisables comme noms de dossiers.')
    if not seeds or len(set(map(str, seeds))) != len(seeds):
        raise ValueError('Les graines doivent être uniques et non vides.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model_id', 'prompt_id', 'seed', 'image_path'])
        writer.writeheader()
        for model in models:
            for prompt_id in prompts:
                for seed in seeds:
                    writer.writerow({'model_id': model, 'prompt_id': prompt_id, 'seed': seed,
                                     'image_path': f'images/{model}/{prompt_id}/seed_{seed}.png'})
    return path


def load_manifest(path, prompts, baseline):
    path = Path(path).resolve()
    rows, keys = [], set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'model_id', 'prompt_id', 'seed', 'image_path'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f'Colonnes requises : {sorted(required)}')
        for line, row in enumerate(reader, 2):
            model, prompt_id, seed, image_path = (row[k].strip() for k in ('model_id','prompt_id','seed','image_path'))
            if not all((model, prompt_id, seed, image_path)):
                raise ValueError(f'Champ vide ligne {line}.')
            if prompt_id not in prompts:
                raise ValueError(f'Prompt inconnu ligne {line} : {prompt_id}')
            key = (model, prompt_id, seed)
            if key in keys:
                raise ValueError(f'Combinaison dupliquée ligne {line} : {key}')
            keys.add(key)
            image = Path(image_path).expanduser()
            if not image.is_absolute():
                image = path.parent / image
            if not image.is_file():
                raise FileNotFoundError(f'Image manquante ligne {line} : {image}')
            rows.append({'model_id': model, 'prompt_id': prompt_id, 'seed': seed, 'image_path': str(image.resolve())})
    if not rows:
        raise ValueError('Le manifeste ne contient aucune image.')
    by_model = defaultdict(set)
    for row in rows:
        by_model[row['model_id']].add((row['prompt_id'], row['seed']))
    if baseline not in by_model:
        raise ValueError(f'Modèle de référence absent : {baseline}')
    if len(by_model) < 2:
        raise ValueError('Il faut au moins deux modèles pour comparer.')
    expected = by_model[baseline]
    for model, combinations in sorted(by_model.items()):
        if combinations != expected:
            raise ValueError(f'Comparaison incomplète pour {model} : {len(expected - combinations)} combinaisons manquantes, {len(combinations - expected)} en trop par rapport à {baseline}.')
    used_prompts = {prompt_id for prompt_id, _ in expected}
    if used_prompts != set(prompts):
        raise ValueError(f'Le manifeste ne couvre pas tous les prompts : {sorted(set(prompts) - used_prompts)}')
    return rows


def _on_white(path):
    with Image.open(path) as image:
        image.load()
        rgba = image.convert('RGBA')
        base = Image.new('RGBA', rgba.size, 'white')
        base.alpha_composite(rgba)
        return base.convert('RGB')


def score_images(rows, prompts, model_name, batch_size=8, device='cpu', hard_negatives=None):
    import torch
    import transformers
    from transformers import CLIPModel, CLIPProcessor
    if batch_size < 1:
        raise ValueError('batch_size doit être positif.')
    model_path = Path(model_name).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Dossier local CLIP introuvable : {model_path}")
    processor = CLIPProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = CLIPModel.from_pretrained(str(model_path), local_files_only=True).to(device).eval()
    processor_state = {
        'image_processor': processor.image_processor.to_dict(),
        'tokenizer_vocab': processor.tokenizer.get_vocab(),
        'special_tokens_map': processor.tokenizer.special_tokens_map,
        'model_max_length': processor.tokenizer.model_max_length,
        'padding_side': processor.tokenizer.padding_side,
        'truncation_side': processor.tokenizer.truncation_side,
    }
    processor_json = json.dumps(processor_state, sort_keys=True, default=str)
    processor_sha256 = hashlib.sha256(processor_json.encode('utf-8')).hexdigest()
    model_json = json.dumps(model.config.to_dict(), sort_keys=True, default=str)
    model_sha256 = hashlib.sha256(model_json.encode('utf-8')).hexdigest()
    # Reject overlong prompts rather than silently scoring a truncated prompt.
    for prompt_id, prompt in prompts.items():
        texts = [prompt, *(hard_negatives or {}).get(prompt_id, [])]
        for text in texts:
            tokens = processor.tokenizer(text, truncation=False)['input_ids']
            if len(tokens) > model.config.text_config.max_position_embeddings:
                raise ValueError(f'Prompt ou contre-prompt {prompt_id} trop long pour CLIP ({len(tokens)} tokens).')

    paired_sizes = {}
    for row in rows:
        with Image.open(row['image_path']) as image:
            image.load()
            size = image.size
        pair = (row['prompt_id'], row['seed'])
        previous = paired_sizes.setdefault(pair, size)
        if previous != size:
            raise ValueError(f'Images appariées de dimensions différentes pour {pair}: {previous} et {size}.')

    result = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        images = [_on_white(row['image_path']) for row in batch]
        inputs = processor(text=[prompts[row['prompt_id']] for row in batch], images=images,
                           return_tensors='pt', padding=True, truncation=False).to(device)
        with torch.inference_mode():
            output = model(**inputs, return_dict=True)
            image_features = torch.nn.functional.normalize(output.image_embeds.float(), dim=-1)
            text_features = torch.nn.functional.normalize(output.text_embeds.float(), dim=-1)
            similarities = (image_features * text_features).sum(dim=-1).cpu().numpy()
        negative_scores = {}
        flat_negatives = []
        flat_images = []
        for index, row in enumerate(batch):
            for text in (hard_negatives or {}).get(row['prompt_id'], []):
                flat_negatives.append((index, text))
                flat_images.append(images[index])
        if flat_negatives:
            negative_inputs = processor(text=[text for _, text in flat_negatives], images=flat_images,
                                        return_tensors='pt', padding=True, truncation=False).to(device)
            with torch.inference_mode():
                negative_output = model(**negative_inputs, return_dict=True)
                negative_image_features = torch.nn.functional.normalize(negative_output.image_embeds.float(), dim=-1)
                negative_text_features = torch.nn.functional.normalize(negative_output.text_embeds.float(), dim=-1)
                negative_similarities = (negative_image_features * negative_text_features).sum(dim=-1).cpu().numpy()
            for (index, text), similarity in zip(flat_negatives, negative_similarities):
                negative_scores.setdefault(index, []).append((text, float(similarity)))

        for index, (row, similarity) in enumerate(zip(batch, similarities)):
            item = dict(row)
            item['prompt'] = prompts[row['prompt_id']]
            item['clip_model_revision'] = getattr(model.config, '_commit_hash', None) or 'unknown'
            item['clip_model_config_sha256'] = model_sha256
            item['clip_processor_sha256'] = processor_sha256
            item['torch_version'] = str(torch.__version__)
            item['transformers_version'] = transformers.__version__
            item['image_width'], item['image_height'] = images[index].size
            item['image_sha256'] = hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()
            item['clip_cosine'] = float(similarity)
            item['clip_similarity_0_100'] = 100 * max(0.0, float(similarity))
            item['clipscore_official'] = 2.5 * max(0.0, float(similarity))
            if index in negative_scores:
                best_text, best_similarity = max(negative_scores[index], key=lambda pair: pair[1])
                item['hard_negative_prompt'] = best_text
                item['hard_negative_cosine'] = best_similarity
                item['hard_negative_margin_0_100'] = 100 * (float(similarity) - best_similarity)
                item['hard_negative_win'] = float(similarity) > best_similarity
            result.append(item)
        print(f'Images évaluées : {min(offset + len(batch), len(rows))}/{len(rows)}', flush=True)
    return result


def compare_by_prompt(rows, baseline, prompt_groups=None, bootstrap_samples=10000, random_seed=42):
    if bootstrap_samples < 1:
        raise ValueError('bootstrap_samples doit être positif.')
    grouped = defaultdict(dict)
    for row in rows:
        key = (row['model_id'], row['prompt_id'], str(row['seed']))
        if key in grouped:
            raise ValueError(f'Combinaison modèle/prompt/graine dupliquée : {key}')
        grouped[key]['clip'] = float(row['clip_similarity_0_100'])
        if 'hard_negative_win' in row:
            grouped[key]['hard_negative_win'] = float(row['hard_negative_win'])
            grouped[key]['hard_negative_margin'] = float(row['hard_negative_margin_0_100'])
    prompts = sorted({prompt for model, prompt, _ in grouped if model == baseline})
    if not prompts:
        raise ValueError('Aucun prompt pour la référence.')
    models = sorted({model for model, _, _ in grouped})
    combinations_by_model = {
        model: {(prompt, seed) for candidate, prompt, seed in grouped if candidate == model}
        for model in models
    }
    expected_combinations = combinations_by_model[baseline]
    for model, combinations in combinations_by_model.items():
        if combinations != expected_combinations:
            raise ValueError(
                f'Comparaison non appariée pour {model} : '
                f'{len(expected_combinations - combinations)} combinaisons manquantes, '
                f'{len(combinations - expected_combinations)} en trop.'
            )
    seeds = {prompt: sorted(seed for model, candidate, seed in grouped if model == baseline and candidate == prompt)
             for prompt in prompts}
    if any(not seed_list for seed_list in seeds.values()):
        raise ValueError('Des prompts n’ont aucune graine de référence.')
    for prompt in prompts:
        for seed in seeds[prompt]:
            if (baseline, prompt, seed) not in grouped:
                raise ValueError(f'Paire de référence manquante : {(prompt, seed)}.')
            for model in models:
                if (model, prompt, seed) not in grouped:
                    raise ValueError(f'Paire manquante pour {model} : {(prompt, seed)}.')

    prompt_groups = prompt_groups or {}
    by_family = defaultdict(list)
    for prompt in prompts:
        by_family[prompt_groups.get(prompt, 'all')].append(prompt)

    rng = np.random.default_rng(random_seed)
    out = []
    for model in models:
        prompt_means = {
            prompt: float(np.mean([grouped[(model, prompt, seed)]['clip'] for seed in seeds[prompt]]))
            for prompt in prompts
        }
        deltas = {
            prompt: np.array([grouped[(model, prompt, seed)]['clip'] - grouped[(baseline, prompt, seed)]['clip']
                              for seed in seeds[prompt]])
            for prompt in prompts
        }
        delta_by_prompt = np.array([float(values.mean()) for values in deltas.values()])
        bootstrap = np.empty(bootstrap_samples, dtype=np.float64)
        families = sorted(by_family)
        for sample in range(bootstrap_samples):
            sampled_prompt_means = []
            for family in families:
                family_prompts = by_family[family]
                chosen = rng.choice(family_prompts, size=len(family_prompts), replace=True)
                for prompt in chosen:
                    prompt_deltas = deltas[prompt]
                    sampled_seeds = rng.choice(prompt_deltas, size=len(prompt_deltas), replace=True)
                    sampled_prompt_means.append(float(sampled_seeds.mean()))
            bootstrap[sample] = float(np.mean(sampled_prompt_means))
        confidence = np.percentile(bootstrap, [2.5, 97.5])

        has_negatives = all('hard_negative_win' in grouped[(model, prompt, seed)]
                            for prompt in prompts for seed in seeds[prompt])
        summary = {
            'model_id': model, 'baseline': baseline,
            'mean_clip_similarity_0_100': float(np.mean(list(prompt_means.values()))),
            'mean_clipscore_official': float(np.mean([
                np.mean([grouped[(model, prompt, seed)]['clip'] / 100 * 2.5 for seed in seeds[prompt]])
                for prompt in prompts
            ])),
            'delta_vs_baseline': float(delta_by_prompt.mean()),
            'delta_ci_95_low': float(confidence[0]), 'delta_ci_95_high': float(confidence[1]),
            'n_prompts': len(prompts), 'n_images': sum(len(seeds[p]) for p in prompts),
            'bootstrap_samples': bootstrap_samples,
            'bootstrap_unit': 'prompt_family_then_prompt_then_seed',
        }
        if has_negatives:
            summary['hard_negative_accuracy'] = float(np.mean([
                grouped[(model, prompt, seed)]['hard_negative_win']
                for prompt in prompts for seed in seeds[prompt]
            ]))
            summary['hard_negative_margin_0_100'] = float(np.mean([
                grouped[(model, prompt, seed)]['hard_negative_margin']
                for prompt in prompts for seed in seeds[prompt]
            ]))
        out.append(summary)
    return out


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('Aucune ligne à sauvegarder.')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
