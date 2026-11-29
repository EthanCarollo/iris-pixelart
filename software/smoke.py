"""Generate one sprite through the same stdio connection as an MCP client."""

import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("iris_mcp.py").resolve())],
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("generate_sprite", {
                "prompt": "A small green frog mage with a wooden staff, front view, pixel art sprite on a plain white background.",
                "width": 96, "height": 96, "steps": 12, "seed": 42,
            })
    if result.isError:
        raise SystemExit(result.content[0].text)
    if len(result.content) != 2:
        raise SystemExit("Le résultat MCP doit contenir les métadonnées et le PNG.")
    metadata, image = result.content
    if image.type != "image" or image.mimeType != "image/png":
        raise SystemExit("Le résultat MCP ne contient pas de PNG.")
    output = Path(json.loads(metadata.text)["path"])
    if not output.is_file():
        raise SystemExit(f"PNG introuvable sur disque : {output}")
    print(output)


if __name__ == "__main__":
    asyncio.run(main())
