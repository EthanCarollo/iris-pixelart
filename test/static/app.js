const form = document.querySelector('#form');
const model = document.querySelector('#model');
const loraMode = document.querySelector('#lora-mode');
const renderMode = document.querySelector('#render-mode');
const button = document.querySelector('#submit');
const cancelBtn = document.querySelector('#cancel');
let activeJobId = null;
const msg = document.querySelector('#message');
const state = document.querySelector('#state');
const img = document.querySelector('#image');
const empty = document.querySelector('#empty');
const download = document.querySelector('#download');
const singleOutput = document.querySelector('#single-output');
const pairedOutput = document.querySelector('#paired-output');
const baseImage = document.querySelector('#base-image');
const baseEmpty = document.querySelector('#base-empty');
const baseDownload = document.querySelector('#base-download');
const loraImage = document.querySelector('#lora-image');
const loraEmpty = document.querySelector('#lora-empty');
const loraDownload = document.querySelector('#lora-download');
const generateTab = document.querySelector('#tab-generate');
const examplesTab = document.querySelector('#tab-examples');
const generatePanel = document.querySelector('#generate-panel');
const examplesPanel = document.querySelector('#examples-panel');
const modeSimple = document.querySelector('#mode-simple');
const modeAdvanced = document.querySelector('#mode-advanced');
const advancedOptions = document.querySelector('#advanced-options');
const prepromptSelect = document.querySelector('#preprompt-select');
const prepromptBadge = document.querySelector('#preprompt-badge');
const negPrepromptSelect = document.querySelector('#neg-preprompt-select');
const promptInput = document.querySelector('#prompt');
const negativeInput = document.querySelector('#negative');
const palettePreset = document.querySelector('#palette-preset');
const paletteInput = document.querySelector('#palette');
const paletteSwatches = document.querySelector('#palette-swatches');

let positivePreprompts = [];
let negativePreprompts = [];

function updatePrepromptBadge() {
  const posText = promptInput.value.trim();
  const negText = negativeInput.value;
  const posMatch = positivePreprompts.find(item => item.prompt === posText);
  const negMatch = negativePreprompts.find(item => item.prompt === negText);
  prepromptSelect.value = posMatch ? posMatch.prompt : 'custom';
  negPrepromptSelect.value = negMatch ? negMatch.prompt : '__custom__';
  if (posMatch && negMatch) {
    prepromptBadge.textContent = 'Pré-encodé · sans text encoder';
    prepromptBadge.classList.remove('badge-warn');
  } else {
    prepromptBadge.textContent = 'Prompt personnalisé · charge le text encoder';
    prepromptBadge.classList.add('badge-warn');
  }
}

async function loadPreprompts() {
  try {
    const response = await fetch('/api/preprompts');
    if (!response.ok) return;
    const data = await response.json();
    positivePreprompts = data.positive || [];
    negativePreprompts = data.negative || [];

    prepromptSelect.innerHTML = '';
    for (const item of positivePreprompts) {
      const option = document.createElement('option');
      option.value = item.prompt;
      option.textContent = item.label;
      prepromptSelect.appendChild(option);
    }
    const customPos = document.createElement('option');
    customPos.value = 'custom';
    customPos.textContent = 'Personnalisé (charge le text encoder)';
    prepromptSelect.appendChild(customPos);

    negPrepromptSelect.innerHTML = '';
    for (const item of negativePreprompts) {
      const option = document.createElement('option');
      option.value = item.prompt;
      option.textContent = item.label;
      negPrepromptSelect.appendChild(option);
    }
    const customNeg = document.createElement('option');
    customNeg.value = '__custom__';
    customNeg.textContent = 'Personnalisé';
    negPrepromptSelect.appendChild(customNeg);

    updatePrepromptBadge();
  } catch {
    // Ignore preprompt fetch failure.
  }
}

prepromptSelect.addEventListener('change', () => {
  if (prepromptSelect.value !== 'custom') {
    promptInput.value = prepromptSelect.value;
  }
  updatePrepromptBadge();
});

negPrepromptSelect.addEventListener('change', () => {
  if (negPrepromptSelect.value !== '__custom__') {
    negativeInput.value = negPrepromptSelect.value;
  }
  updatePrepromptBadge();
});

promptInput.addEventListener('input', updatePrepromptBadge);
negativeInput.addEventListener('input', updatePrepromptBadge);
loadPreprompts();

function updatePaletteUI() {
  const raw = paletteInput.value.trim();
  if (!raw) {
    palettePreset.value = '';
    paletteSwatches.innerHTML = '';
    paletteSwatches.hidden = true;
    return;
  }
  const match = [...palettePreset.options].find(opt => opt.value === raw);
  palettePreset.value = match ? match.value : '__custom__';
  try {
    const colors = parsePalette(raw);
    paletteSwatches.innerHTML = '';
    for (const color of colors) {
      const chip = document.createElement('span');
      chip.style.setProperty('--swatch', color);
      chip.textContent = color;
      paletteSwatches.appendChild(chip);
    }
    paletteSwatches.hidden = colors.length === 0;
  } catch {
    paletteSwatches.innerHTML = '';
    paletteSwatches.hidden = true;
  }
}

palettePreset.addEventListener('change', () => {
  if (palettePreset.value !== '__custom__') {
    paletteInput.value = palettePreset.value;
  }
  updatePaletteUI();
});

paletteInput.addEventListener('input', updatePaletteUI);
updatePaletteUI();

function setInterfaceMode(mode) {
  const advanced = mode === 'advanced';
  modeSimple.setAttribute('aria-pressed', String(!advanced));
  modeAdvanced.setAttribute('aria-pressed', String(advanced));
  advancedOptions.hidden = !advanced;
}

modeSimple.addEventListener('click', () => setInterfaceMode('simple'));
modeAdvanced.addEventListener('click', () => setInterfaceMode('advanced'));
setInterfaceMode('simple');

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
  const compare = renderMode.value === 'compare';
  document.querySelector('#model-hint').textContent = qwen
    ? 'Qwen utilise un modèle de diffusion latent avec canal alpha.'
    : 'Iris3B génère directement en espace RGB en BF16 (avec déchargement partiel en RAM CPU).';
  document.querySelector('#precision-hint').hidden = qwen;
  loraMode.options[0].textContent = qwen
    ? 'Avec le LoRA Pixel Art V2'
    : 'Avec le LoRA Pixel Art V1.1';
  document.querySelector('#palette-hint').textContent = qwen
    ? 'Codes HEX séparés par des virgules. Pour Qwen, la palette est appliquée après génération, sans tramage.'
    : 'Codes HEX séparés par des virgules. Iris limite les couleurs du PNG ; jusqu’à 16 couleurs sont aussi ajoutées au prompt.';
  for (const id of ['width', 'height']) {
    const dimension = document.querySelector('#' + id);
    dimension.min = qwen ? 32 : 64;
    dimension.step = qwen ? 32 : 16;
    if (Number(dimension.value) < Number(dimension.min)) dimension.value = dimension.min;
  }
  document.querySelector('#lora-choice').hidden = compare;
  document.querySelector('#render-hint').textContent = compare
    ? 'Génère d’abord sans LoRA, puis avec LoRA, avec le même prompt, la même seed et les mêmes réglages.'
    : 'Générez une seule image avec le LoRA choisi.';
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
renderMode.addEventListener('change', updateModelHint);
updateModelHint();
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function pollStartupStatus() {
  try {
    for (;;) {
      if (button.disabled) return;
      const response = await fetch('/api/status');
      if (!response.ok) return;
      const data = await response.json();
      if (button.disabled) return;
      if (data.status === 'loading') {
        state.textContent = 'CHARGEMENT IRIS3B BF16…';
        msg.textContent = data.message || '';
        await sleep(1500);
        continue;
      }
      if (data.status === 'error') {
        state.textContent = 'ERREUR';
        msg.textContent = data.message || 'Erreur lors du chargement d’Iris3B BF16.';
        return;
      }
      state.textContent = 'PRÊT';
      msg.textContent = '';
      return;
    }
  } catch {
    // Ignore transient polling errors during startup.
  }
}

pollStartupStatus();

cancelBtn.addEventListener('click', async () => {
  if (!activeJobId) return;
  cancelBtn.disabled = true;
  state.textContent = 'ARRÊT EN COURS…';
  try {
    await fetch(`/api/jobs/${activeJobId}/cancel`, { method: 'POST' });
  } catch {
    // Ignore transient network errors on cancel.
  }
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  msg.textContent = '';
  button.disabled = true;
  cancelBtn.hidden = false;
  cancelBtn.disabled = false;
  activeJobId = null;
  state.textContent = 'EN COURS';
  const raw = Object.fromEntries(new FormData(form));
  for (const key of ['width', 'height', 'seed', 'steps', 'guidance']) raw[key] = Number(raw[key]);
  raw.compare_lora = raw.render_mode === 'compare';
  raw.use_lora = raw.lora_mode === 'lora';
  delete raw.render_mode;
  delete raw.lora_mode;

  singleOutput.hidden = raw.compare_lora;
  pairedOutput.hidden = !raw.compare_lora;
  for (const [image, placeholder, link] of [
    [baseImage, baseEmpty, baseDownload], [loraImage, loraEmpty, loraDownload],
  ]) {
    image.hidden = true;
    placeholder.hidden = false;
    link.hidden = true;
    image.removeAttribute('src');
  }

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
    activeJobId = job.id;

    let lastPreview = '';
    for (;;) {
      await sleep(500);
      response = await fetch('/api/jobs/' + job.id);
      const result = await response.json();
      if (!response.ok) throw Error(result.detail || 'Impossible de suivre la génération.');
      for (const item of result.images || []) {
        const target = item.variant === 'base' ? baseImage : loraImage;
        const placeholder = item.variant === 'base' ? baseEmpty : loraEmpty;
        const link = item.variant === 'base' ? baseDownload : loraDownload;
        target.src = item.image_url + '?v=' + Date.now();
        target.hidden = false;
        placeholder.hidden = true;
        link.href = item.image_url;
        link.hidden = false;
      }
      if (result.preview_url && result.preview_url !== lastPreview) {
        if (raw.compare_lora) {
          const target = result.current_variant === 'lora' ? loraImage : baseImage;
          const placeholder = result.current_variant === 'lora' ? loraEmpty : baseEmpty;
          target.src = result.preview_url;
          target.hidden = false;
          placeholder.hidden = true;
        } else {
          img.src = result.preview_url;
          img.hidden = false;
          empty.hidden = true;
        }
        lastPreview = result.preview_url;
      }
      if (result.status === 'error') throw Error(result.message);
      if (result.status === 'cancelled') {
        state.textContent = 'ARRÊTÉ';
        msg.textContent = result.message || 'Génération arrêtée.';
        return;
      }
      if (raw.compare_lora) {
        const current = result.current_variant === 'lora' ? 'AVEC LORA' : 'SANS LORA';
        state.textContent = result.step && result.total
          ? `${current} · DÉBRUITAGE ${result.step}/${result.total}`
          : result.message || current;
      } else if (result.step && result.total) {
        state.textContent = `DÉBRUITAGE ${result.step}/${result.total}`;
      }
      if (result.status === 'done') {
        if (raw.compare_lora) {
          const modelName = raw.model === 'iris' ? 'IRIS3B' : 'QWEN IMAGE 2.1';
          document.querySelector('#paired-details').textContent = `${modelName} · ${raw.width}×${raw.height} · SEED ${raw.seed} · ${raw.steps} STEPS${raw.palette?.length ? ` · PALETTE ${raw.palette.length} COULEURS` : ''}`;
          state.textContent = 'TERMINÉ';
          break;
        }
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
    activeJobId = null;
    button.disabled = false;
    cancelBtn.hidden = true;
    cancelBtn.disabled = false;
  }
});
