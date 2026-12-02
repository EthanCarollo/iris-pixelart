"""Stream Iris-3B FP8 denoising previews and save the final PNG."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from iris_service import build_iris_model_config, run_iris_generation, write_json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'software') not in sys.path:
    sys.path.insert(0, str(ROOT / 'software'))

from iris_mcp import IrisEngine  # noqa: E402


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    output = Path(sys.argv[2])
    progress_path = Path(sys.argv[3])
    preview_path = Path(sys.argv[4])

    progress_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(progress_path, {'step': 0, 'total': request['steps'], 'message': 'Chargement d’Iris3B FP8…'})
    with TemporaryDirectory(prefix='iris-test-') as temporary:
        staging = Path(temporary) / 'iris-3b'
        model = build_iris_model_config(staging, use_lora=request.get('use_lora', True))
        engine = IrisEngine(staging)
        engine.model = model
        try:
            with engine.connect() as (url, headers):
                run_iris_generation(engine.client, url, headers, model, request, output, progress_path, preview_path)
        finally:
            engine.stop()
            engine.client.close()


if __name__ == '__main__':
    main()
