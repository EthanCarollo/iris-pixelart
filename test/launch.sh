#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"
URL="http://${HOST}:${PORT}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: Python virtualenv not found at ${PYTHON_BIN}" >&2
  echo "Create it with: uv venv --python 3.12 test/.venv && uv pip install --python test/.venv/bin/python -r test/requirements.txt" >&2
  exit 1
fi

open_browser() {
  local target="$1"
  for _ in $(seq 1 30); do
    if command -v curl >/dev/null 2>&1 && curl -fsS "${target}" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done

  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${target}" >/dev/null 2>&1 &
  elif command -v wslview >/dev/null 2>&1; then
    wslview "${target}" >/dev/null 2>&1 &
  fi
}

if [[ "${NO_BROWSER:-0}" != "1" ]] && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  open_browser "${URL}" &
fi

echo "Starting Sharm Pixel Art Lab at ${URL}"
exec "${PYTHON_BIN}" -m uvicorn app:app --app-dir "${SCRIPT_DIR}" --host "${HOST}" --port "${PORT}"
