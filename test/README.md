# Sharm Pixel Art Lab

A local web interface to try the Iris Pixel Art V2 and Qwen-Image-2.1 Pixel Art V2 adapters with the same prompt, seed, image size and inference settings. Images are saved in `test/outputs/` and can be downloaded from the browser.

## Requirements

- Linux or Windows with WSL2, an NVIDIA GPU and working CUDA drivers. Iris uses the existing AI Toolkit setup described in [software/README.md](../software/README.md). Qwen is a much larger model and also needs substantial disk space and system RAM.
- Python 3.11 or 3.12 and internet access to install dependencies and download model weights. Hugging Face may require authentication while a repository is private.
- The [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) restricts use to non-commercial research and evaluation unless a separate commercial license has been obtained.

Run the following from the repository root in WSL or Linux:

```bash
python3 -m venv test/.venv
test/.venv/bin/python -m pip install -r test/requirements.txt
```

To enable Qwen, create its separate environment and install PyTorch appropriate for your GPU from [PyTorch's installation instructions](https://pytorch.org/get-started/locally/). Then install the Qwen pipeline:

```bash
python3 -m venv test/.venv-qwen
# Install CUDA-enabled PyTorch in test/.venv-qwen first.
test/.venv-qwen/bin/python -m pip install 'git+https://github.com/huggingface/diffusers.git@08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb' 'transformers>=5.17' accelerate peft safetensors pillow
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

Iris uses the same environment variables as `software/iris_mcp.py`. Set `IRIS_LORA_PATH` to an existing local V2 adapter to avoid downloading it; otherwise the adapter is fetched from `ethanzxv/Sharm-Iris-PixelArt-V2-20261130`. See [the MCP setup](../software/README.md) for the required Iris model, Qwen3-VL text encoder and AI Toolkit configuration.

Qwen defaults to `Qwen/Qwen-Image-2.1` and `ethanzxv/Sharm-QwenImage2.1-PixelArt-V2-20261130`. Set `QWEN_BASE_MODEL` or `QWEN_LORA` to use another compatible local path or Hub repository. If the adapter is still private, authenticate locally with `hf auth login` in the Qwen environment. Do not put tokens in the source files.

Qwen dimensions must be multiples of 32; Iris dimensions must be multiples of 16. Qwen can output RGBA, but the pixel-art LoRA was trained on RGB-derived images and transparent output is not guaranteed. Neither model guarantees an exact green background without post-processing.
