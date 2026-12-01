"""Palette mapping shared by local test workers."""
from PIL import Image


def apply_palette(image, colors):
    """Map RGB pixels to an allowed palette without dithering; keep transparency."""
    entries = b''.join(bytes.fromhex(color[1:]) for color in colors)
    reference = Image.new('P', (1, 1))
    reference.putpalette(entries + entries[-3:] * (256 - len(colors)))

    rgba = image.convert('RGBA')
    has_alpha = 'A' in image.getbands() or 'transparency' in image.info
    mapped = rgba.convert('RGB').quantize(palette=reference, dither=Image.Dither.NONE).convert('RGB')
    if has_alpha:
        mapped.putalpha(rgba.getchannel('A'))
    return mapped
