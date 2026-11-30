#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

groups=()
if [[ "${1:-}" == "--experiment" ]]; then
    groups=(--group experiment)
    shift
fi
UV_PROJECT_ENVIRONMENT="$PWD/.local/mcp" uv sync --python 3.12 "${groups[@]}"
if [[ ! -f .env ]]; then
    cp .env.example .env
fi

if [[ "${1:-}" == "--install-engine" ]]; then
    toolkit="${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart/ai-toolkit"
    if [[ ! -f "$toolkit/run.py" ]]; then
        mkdir -p -- "$(dirname -- "$toolkit")"
        git clone --depth 1 --recurse-submodules https://github.com/ostris/ai-toolkit.git "$toolkit"
    fi
    if [[ ! -x "$toolkit/venv/bin/python" ]]; then
        uv venv --python 3.12 "$toolkit/venv"
    fi
    uv pip install --python "$toolkit/venv/bin/python" \
        --index-url https://download.pytorch.org/whl/cu130 \
        torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0
    (
        cd -- "$toolkit"
        uv pip install --python venv/bin/python -r requirements.txt
    )
elif [[ $# != 0 ]]; then
    echo 'Usage: bash setup.sh [--experiment] [--install-engine]' >&2
    exit 2
fi
