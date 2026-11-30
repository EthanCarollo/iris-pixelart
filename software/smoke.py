"""Check the MCP connection or generate a sprite over stdio."""

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image


async def main(args):
    palette = args.color
    inputs = {
        "prompt": "A small green frog mage with a wooden staff, front view, pixel art sprite on a plain white background.",
        "width": args.width, "height": args.height, "steps": args.steps, "seed": 42,
    }
    if palette is not None:
        inputs["palette"] = palette
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("iris_mcp.py").resolve())],
        env={key: value for key, value in os.environ.items()
             if key.startswith("IRIS_") or key in {"XDG_DATA_HOME", "CUDA_VISIBLE_DEVICES"}},
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            initialized = await session.initialize()
            tools = await session.list_tools()
            if not any(tool.name == "generate_sprite" for tool in tools.tools):
                raise SystemExit("Le serveur MCP n’expose pas generate_sprite.")
            if args.connect_only:
                print(f"MCP {initialized.protocolVersion} · {initialized.serverInfo.name} · generate_sprite disponible")
                return
            result = await session.call_tool("generate_sprite", inputs)
    if result.isError:
        raise SystemExit(result.content[0].text)
    if len(result.content) != 2:
        raise SystemExit("Le résultat MCP doit contenir les métadonnées et le PNG.")
    metadata, image = result.content
    if image.type != "image" or image.mimeType != "image/png":
        raise SystemExit("Le résultat MCP ne contient pas de PNG.")
    metadata = json.loads(metadata.text)
    if args.expect_lora and metadata.get("lora") != args.expect_lora:
        raise SystemExit(f"LoRA inattendu : {metadata.get('lora')!r}")
    output = Path(metadata["path"])
    if not output.is_file():
        raise SystemExit(f"PNG introuvable sur disque : {output}")
    if output.read_bytes() != base64.b64decode(image.data, validate=True):
        raise SystemExit("Le PNG retourné diffère du fichier enregistré.")
    with Image.open(output) as png:
        if png.size != (inputs["width"], inputs["height"]):
            raise SystemExit(f"Dimensions PNG inattendues : {png.size}")
        if palette is not None:
            counted = png.convert("RGB").getcolors(maxcolors=256)
            if counted is None:
                raise SystemExit("Le sprite contient plus de 256 couleurs.")
            colors = {"#" + bytes(color).hex().upper() for _, color in counted}
            if colors - {color.upper() for color in palette} or colors != set(metadata["colors_used"]):
                raise SystemExit(f"Couleurs de sortie inattendues : {sorted(colors)}")
            print("Couleurs utilisées :", ", ".join(sorted(colors)))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect-only", action="store_true", help="Initialize MCP and list tools without GPU inference.")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--expect-lora", help="Expected LoRA filename in the response.")
    parser.add_argument("--color", action="append", help="RGB color #RRGGBB. Repeat to constrain the output palette.")
    asyncio.run(main(parser.parse_args()))
