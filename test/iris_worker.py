"""Run the existing Iris MCP server and save its PNG result."""
import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
request = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
output = Path(sys.argv[2])

async def main():
    env = os.environ.copy()
    if not env.get('IRIS_LORA_PATH'):
        env['IRIS_LORA_PATH'] = hf_hub_download('ethanzxv/Sharm-Iris-PixelArt-V2-20261130', 'adapter_model.safetensors')
    server = StdioServerParameters(command=sys.executable, args=[str(ROOT/'software/iris_mcp.py')], env=env)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            args = {k: request[k] for k in ('prompt','negative_prompt','width','height','seed','steps','guidance')}
            result = await session.call_tool('generate_sprite', args)
            if result.isError:
                raise RuntimeError(str(result.content))
            images = [item for item in result.content if getattr(item, 'type', None) == 'image']
            if len(images) != 1:
                raise RuntimeError('Iris did not return exactly one image.')
            output.write_bytes(base64.b64decode(images[0].data, validate=True))

asyncio.run(main())
