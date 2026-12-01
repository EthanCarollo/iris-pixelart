const form = document.querySelector('#form');
const model = document.querySelector('#model');
const loraMode = document.querySelector('#lora-mode');
const button = document.querySelector('#submit');
const msg = document.querySelector('#message');
const state = document.querySelector('#state');
const img = document.querySelector('#image');
const empty = document.querySelector('#empty');
const download = document.querySelector('#download');
const generateTab = document.querySelector('#tab-generate');
const examplesTab = document.querySelector('#tab-examples');
const generatePanel = document.querySelector('#generate-panel');
const examplesPanel = document.querySelector('#examples-panel');

function activateTab(name, moveFocus = false) {
  const showExamples = name === 'examples';
  generateTab.setAttribute('aria-selected', String(!showExamples));
  examplesTab.setAttribute('aria-selected', String(showExamples));
  generateTab.tabIndex = showExamples ? -1 : 0;
  examplesTab.tabIndex = showExamples ? 0 : -1;
  generatePanel.hidden = showExamples;
  examplesPanel.hidden = !showExamples;
  if (moveFocus) (showExamples ? examplesTab : generateTab).focus();
}

generateTab.addEventListener('click', () => activateTab('generate'));
examplesTab.addEventListener('click', () => activateTab('examples'));
document.querySelector('.tabs').addEventListener('keydown', event => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
  event.preventDefault();
  const next = event.key === 'Home' ? 'generate'
    : event.key === 'End' ? 'examples'
      : event.key === 'ArrowRight'
        ? (event.target === generateTab ? 'examples' : 'generate')
        : (event.target === examplesTab ? 'generate' : 'examples');
  activateTab(next, true);
});

function updateModelHint() {
  const qwen = model.value === 'qwen';
  document.querySelector('#model-hint').textContent = qwen
    ? 'Qwen utilise un modèle de diffusion latent avec canal alpha.'
    : 'Iris3B génère directement en espace RGB. Transformeur en QFloat8 ; encodeur texte en BF16 complet.';
  document.querySelector('#precision-hint').hidden = qwen;
  loraMode.options[0].textContent = qwen
    ? 'Avec le LoRA Pixel Art V2'
    : 'Avec le LoRA Pixel Art V1';
  document.querySelector('#palette-hint').textContent = qwen
    ? 'Codes HEX séparés par des virgules. Pour Qwen, la palette est appliquée après génération, sans tramage.'
    : 'Codes HEX séparés par des virgules. Iris limite les couleurs du PNG ; jusqu’à 16 couleurs sont aussi ajoutées au prompt.';
  for (const id of ['width', 'height']) document.querySelector('#' + id).step = qwen ? 32 : 16;
}

function parsePalette(value) {
  const colors = value.trim().split(/[\s,;]+/).filter(Boolean)
    .map(color => color.startsWith('#') ? color : '#' + color);
  if (colors.length > 256) throw Error('Une palette peut contenir au maximum 256 couleurs.');
  const invalid = colors.filter(color => !/^#[0-9A-Fa-f]{6}$/.test(color));
  if (invalid.length) throw Error(`Code(s) HEX invalide(s) : ${invalid.join(', ')}. Utilisez le format #RRGGBB.`);
  return [...new Set(colors.map(color => color.toUpperCase()))];
}

model.addEventListener('change', updateModelHint);
updateModelHint();
document.querySelectorAll('.use-example').forEach(button => {
  button.addEventListener('click', () => {
    model.value = button.dataset.model;
    loraMode.value = button.dataset.useLora === 'true' ? 'lora' : 'base';
    form.elements.prompt.value = button.dataset.prompt;
    form.elements.palette.value = button.dataset.palette || '';
    for (const key of ['width', 'height', 'seed', 'steps', 'guidance']) {
      form.elements[key].value = button.dataset[key];
    }
    updateModelHint();
    activateTab('generate');
    form.elements.prompt.focus();
  });
});
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

form.addEventListener('submit', async event => {
  event.preventDefault();
  msg.textContent = '';
  button.disabled = true;
  state.textContent = 'EN COURS';
  const raw = Object.fromEntries(new FormData(form));
  for (const key of ['width', 'height', 'seed', 'steps', 'guidance']) raw[key] = Number(raw[key]);
  raw.use_lora = raw.lora_mode === 'lora';
  delete raw.lora_mode;

  try {
    const palette = parsePalette(raw.palette || '');
    if (palette.length) raw.palette = palette;
    else delete raw.palette;

    let response = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(raw),
    });
    let job = await response.json();
    if (!response.ok) throw Error(typeof job.detail === 'string' ? job.detail : JSON.stringify(job.detail));

    let lastPreview = '';
    for (;;) {
      await sleep(500);
      response = await fetch('/api/jobs/' + job.id);
      const result = await response.json();
      if (!response.ok) throw Error(result.detail || 'Impossible de suivre la génération.');
      if (result.status === 'error') throw Error(result.message);
      if (result.preview_url && result.preview_url !== lastPreview) {
        img.src = result.preview_url;
        img.hidden = false;
        empty.hidden = true;
        lastPreview = result.preview_url;
      }
      if (result.step && result.total) {
        state.textContent = `DÉBRUITAGE ${result.step}/${result.total}`;
      }
      if (result.status === 'done') {
        img.src = result.image_url + '?v=' + Date.now();
        img.hidden = false;
        empty.hidden = true;
        download.href = result.image_url;
        download.hidden = false;
        const paletteInfo = raw.palette?.length ? ` · PALETTE ${raw.palette.length} COULEURS` : '';
        const modelInfo = raw.use_lora ? 'AVEC LORA' : 'SANS LORA';
        const modelName = raw.model === 'iris' ? 'IRIS3B' : 'QWEN IMAGE 2.1';
        document.querySelector('#details').textContent = `${modelName} · ${modelInfo} · ${raw.width}×${raw.height} · SEED ${raw.seed} · ${raw.steps} STEPS${paletteInfo}`;
        state.textContent = 'TERMINÉ';
        break;
      }
      if (result.message) msg.textContent = result.message;
    }
    msg.textContent = '';
  } catch (error) {
    state.textContent = 'ERREUR';
    msg.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
