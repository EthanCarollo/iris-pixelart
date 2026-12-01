# Sharm Pixel Art Lab

A local web interface to try Iris Pixel Art V1 and Qwen-Image-2.1 Pixel Art V2, with or without their LoRAs, using the same prompt, seed, image size and inference settings. Images are saved in `test/outputs/` and can be downloaded from the browser.

## Requirements

- Linux or Windows with WSL2, an NVIDIA GPU and working CUDA drivers. Iris uses the existing AI Toolkit setup described in [software/README.md](../software/README.md). Qwen is a much larger model and also needs substantial disk space and system RAM.
- Python 3.11 or 3.12 and internet access to install dependencies and download model weights. Hugging Face may require authentication while a repository is private.
- The [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) restricts use to non-commercial research and evaluation unless a separate commercial license has been obtained.

Prepare Iris locally from the repository root in WSL or Linux. This installs the AI Toolkit inference engine and downloads the Iris base model and Qwen3-VL text encoder (about 21 GB when they are not already cached):

```bash
bash software/setup.sh --install-engine --download-models
```

Create the test-site environment and install its dependencies:

```bash
uv venv --python 3.12 test/.venv
uv pip install --python test/.venv/bin/python -r test/requirements.txt
```

To enable Qwen, create its separate environment and install PyTorch appropriate for your GPU from [PyTorch's installation instructions](https://pytorch.org/get-started/locally/). Then install the Qwen pipeline:

```bash
uv venv --python 3.12 test/.venv-qwen
# Install CUDA-enabled PyTorch in test/.venv-qwen first.
uv pip install --python test/.venv-qwen/bin/python 'git+https://github.com/huggingface/diffusers.git@08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb' 'transformers>=5.17' accelerate peft safetensors pillow psutil
```

Qwen's default is sequential CPU offloading, which reduces VRAM requirements but can be slow. It does not reduce the roughly 33 GB of BF16 weights that must be held in system memory or swap. Allow at least 36 GiB of available RAM plus swap for this configuration; the application checks this before loading and reports the available amount. In WSL, this depends on the WSL memory and swap limits, not just the physical RAM in Windows. To try with less memory at your own risk, set `QWEN_ALLOW_LOW_MEMORY=1`. Set `QWEN_OFFLOAD=model` for model-level offloading or `QWEN_OFFLOAD=none` to keep the pipeline on the GPU if it fits. A different Python interpreter may be selected with `QWEN_PYTHON`. On Windows without WSL, use the corresponding `.venv\Scripts\python.exe` paths; the existing Iris MCP / AI Toolkit setup must also work in that environment.

For example, on a Windows machine with about 32 GB of RAM, you can increase WSL's swap by editing `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=24GB
swap=24GB
```

Merge these settings with any existing configuration rather than replacing it. Run `wsl --shutdown` in PowerShell to apply them; this stops all running WSL distributions and their processes. Reopen WSL and start the interface again. Disk-backed swap may make Qwen inference very slow; these values are an example, not a guarantee of performance. See [Microsoft's WSL configuration documentation](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).

## Start the interface

```bash
test/.venv/bin/python -m uvicorn app:app --app-dir test --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860>. Generation happens locally, one request at a time. First use may download the base weights and adapter, and each request loads its model in an isolated process to release GPU memory afterwards.

Choose **Une image** or **Comparer Base et LoRA · 2 images** in the generation menu. Comparison mode runs the base first and the LoRA second with the same prompt, seed and settings, then shows the base image above the LoRA image. In single-image mode, choose **Avec le LoRA Pixel Art** or **Sans LoRA · modèle de base** in the LoRA menu. Iris is labeled Iris3B. Its transformer is quantized to QFloat8 for this local setup, while the text encoder runs in full BF16. Iris displays an RGB estimate from every denoising step while it generates; Qwen shows its final image when generation finishes. Small images are enlarged in the preview with sharp pixel edges; downloaded PNG files keep their generated dimensions.

The **Exemples** tab compares saved Iris3B results from `test/static/examples/` for a mushroom, a blue knight and a frog wizard. Each prompt shows base and LoRA outputs with the same seed and settings, both with and without a limited palette.

Iris uses the same environment variables as `software/iris_mcp.py`. Set `IRIS_LORA_PATH` to an existing local adapter to avoid downloading it; otherwise the adapter is fetched from `ethanzxv/Sharm-Iris-PixelArt-V1-20261130`. See [the MCP setup](../software/README.md) for the required Iris model, Qwen3-VL text encoder and AI Toolkit configuration.

Qwen defaults to `Qwen/Qwen-Image-2.1` and `ethanzxv/Sharm-QwenImage2.1-PixelArt-V2-20261130`. Set `QWEN_BASE_MODEL` or `QWEN_LORA` to use another compatible local path or Hub repository. If the adapter is still private, authenticate locally with `hf auth login` in the Qwen environment. Do not put tokens in the source files.

Qwen dimensions must be multiples of 32. Iris3B dimensions must be multiples of 16 and at least 64 pixels in each direction. Qwen can output RGBA, but the pixel-art LoRA was trained on RGB-derived images and transparent output is not guaranteed. Neither model guarantees an exact green background without post-processing.

Enter an optional comma-separated palette in `#RRGGBB` format. Iris limits its PNG to those colors (and also adds palettes of up to 16 colors to the prompt). Qwen does not take palette input during diffusion; the site maps its generated pixels to the palette afterward, without dithering, while preserving alpha.
