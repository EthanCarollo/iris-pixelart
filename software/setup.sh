#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

groups=()
install_engine=false
download_models=false
usage() {
    echo 'Usage: bash setup.sh [--experiment] [--install-engine] [--download-models]'
}
for arg in "$@"; do
    case "$arg" in
        --experiment) groups=(--group experiment) ;;
        --install-engine) install_engine=true ;;
        --download-models) download_models=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if ! command -v uv >/dev/null; then
    echo 'Installe uv, puis relance cette commande.' >&2
    exit 1
fi
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/iris-pixelart"
toolkit="$data_dir/ai-toolkit"
toolkit_commit=c3e949f7d761a927627975ec794c53ffeb0a9004
UV_PROJECT_ENVIRONMENT="$PWD/.local/mcp" uv sync --locked --python 3.12 "${groups[@]}"
if [[ ! -f .env ]]; then
    cp .env.example .env
fi

if "$install_engine"; then
    if [[ ! -f "$toolkit/run.py" ]]; then
        mkdir -p -- "$(dirname -- "$toolkit")"
        git init "$toolkit"
        git -C "$toolkit" fetch --depth 1 https://github.com/ostris/ai-toolkit.git "$toolkit_commit"
        git -C "$toolkit" checkout --detach FETCH_HEAD
        git -C "$toolkit" submodule update --init --recursive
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
fi

if "$download_models"; then
    hf_cli="$toolkit/venv/bin/hf"
    if [[ ! -x "$hf_cli" ]]; then
        hf_cli="$(command -v hf)" || {
            echo 'Installe le CLI hf ou ajoute --install-engine.' >&2
            exit 1
        }
    fi
    mkdir -p "$data_dir/models"
    if [[ ! -e "$data_dir/models/iris-3b" && ! -L "$data_dir/models/iris-3b" ]]; then
        iris_snapshot="$("$hf_cli" download speridlabs/iris-3b config.yaml model.safetensors \
            --revision adc05b909fb05d4276d26aae5a52b36406b2ef26 --quiet)"
        ln -s -- "$iris_snapshot" "$data_dir/models/iris-3b"
    fi
    if [[ ! -e "$data_dir/models/qwen3-vl-4b" && ! -L "$data_dir/models/qwen3-vl-4b" ]]; then
        text_snapshot="$("$hf_cli" download Qwen/Qwen3-VL-4B-Instruct \
            --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --quiet \
            --include '*.json' --include '*.jinja' --include '*.txt' --include '*.model' --include '*.safetensors')"
        ln -s -- "$text_snapshot" "$data_dir/models/qwen3-vl-4b"
    fi
fi

echo "Vérifier la connexion MCP : $PWD/.local/mcp/bin/python $PWD/smoke.py --connect-only"
