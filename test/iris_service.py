"""Persistent Iris-3B FP8 service client for the local test UI."""
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from iris_paths import DATA_HOME, TEST_DIR, config_path, require_files


class GenerationCancelledError(Exception):
    pass


class PersistentIrisService:
    """Keep iris_fp8_server.py alive with Iris3B FP8 + preprompts loaded (no text encoder)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._client = httpx.Client(trust_env=False)
        self._temp_dir: TemporaryDirectory | None = None
        self._process: subprocess.Popen | None = None
        self._base_url: str | None = None
        self._preload_thread: threading.Thread | None = None
        self._status = 'unloaded'
        self._message = ''
        self._health: dict = {}

    def get_status(self) -> dict:
        return {
            'status': self._status,
            'message': self._message,
            'text_encoder_loaded': self._health.get('text_encoder_loaded', False),
            'preprompts_count': self._health.get('preprompts_count', 0),
        }

    def preload_async(self):
        with self._lock:
            if self._status in ('loading', 'ready') and self._process and self._process.poll() is None:
                return
            self._status = 'loading'
            self._message = 'Chargement d’Iris3B BF16 (sans text encoder)…'
            self._preload_thread = threading.Thread(target=self._preload_worker, daemon=True)
            self._preload_thread.start()

    def _preload_worker(self):
        with self._lock:
            try:
                self._start_and_wait_locked()
                self._status = 'ready'
                self._message = 'Iris3B BF16 prêt (preprompts chargés, text encoder non chargé).'
            except Exception as exc:
                self._status = 'error'
                self._message = str(exc)

    def _start_and_wait_locked(self):
        if self._process is not None and self._process.poll() is None and self._base_url is not None:
            return
        self._stop_process_locked()
        self._temp_dir = TemporaryDirectory(prefix='iris-fp8-ui-')
        tmp_path = Path(self._temp_dir.name)
        info_path = tmp_path / 'server.json'
        log_path = tmp_path / 'server.log'

        toolkit = config_path('IRIS_AI_TOOLKIT_DIR', DATA_HOME / 'iris-pixelart/ai-toolkit')
        python = config_path('IRIS_ENGINE_PYTHON', toolkit / 'venv/bin/python')
        server_script = TEST_DIR / 'iris_fp8_server.py'
        require_files(python.parent, python.name)
        require_files(TEST_DIR, 'iris_fp8_server.py')

        with log_path.open('wb') as stream:
            self._process = subprocess.Popen(
                [str(python), str(server_script), str(info_path)],
                cwd=TEST_DIR,
                env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'},
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )

        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and self._process.poll() is None:
                try:
                    info = json.loads(info_path.read_bytes())
                    port = int(info['port'])
                    url = f'http://127.0.0.1:{port}'
                    health = self._client.get(url + '/health', timeout=2)
                    if health.is_success:
                        data = health.json()
                        if data.get('ok') is True and data.get('ready') is True:
                            self._base_url = url
                            self._health = data
                            return
                except (FileNotFoundError, ValueError, httpx.TransportError):
                    pass
                time.sleep(0.25)
            log_tail = log_path.read_text(encoding='utf8', errors='replace')[-2000:] if log_path.is_file() else ''
            raise RuntimeError(f'Iris3B FP8 server did not start.\n{log_tail}')
        except BaseException:
            self._stop_process_locked()
            raise

    def generate(self, request: dict, output: Path, progress_path: Path, preview_path: Path):
        with self._lock:
            if self._process is None or self._process.poll() is not None or self._base_url is None:
                self._status = 'loading'
                self._message = 'Chargement d’Iris3B BF16…'
                self._start_and_wait_locked()
                self._status = 'ready'
                self._message = 'Iris3B BF16 prêt.'
            assert self._base_url is not None
            payload = {
                **request,
                'output_path': str(output),
                'progress_path': str(progress_path),
                'preview_path': str(preview_path),
            }
            response = self._client.post(self._base_url + '/generate', json=payload, timeout=3600)
            data = response.json()
            if data.get('cancelled'):
                raise GenerationCancelledError(data.get('error') or 'Génération arrêtée.')
            if not response.is_success or not data.get('ok'):
                raise RuntimeError(data.get('error') or f'Generation failed with HTTP {response.status_code}')
            # Refresh health so UI knows if text_encoder was lazily loaded.
            try:
                health = self._client.get(self._base_url + '/health', timeout=2)
                if health.is_success:
                    self._health = health.json()
            except httpx.TransportError:
                pass

    def cancel(self):
        url = self._base_url
        if not url:
            return
        try:
            self._client.post(url + '/cancel', timeout=2)
        except httpx.TransportError:
            pass

    def _stop_process_locked(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None
        self._base_url = None
        self._health = {}
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def stop(self):
        with self._lock:
            self._stop_process_locked()
            self._status = 'unloaded'
            self._message = ''

    def close(self):
        self.stop()
        self._client.close()
