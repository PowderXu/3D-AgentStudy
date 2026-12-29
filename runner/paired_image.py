"""Use one crop and orientation for editor and independent review comparisons."""

from PIL import Image, ImageDraw


def pair(capture, render, frame, dest):
    sheet = Image.new("RGB", (1152, 808), "#14262a")
    pen = ImageDraw.Draw(sheet)
    for i, (label, path) in enumerate([("Photograph", capture), ("Candidate", render)]):
        with Image.open(path) as image:
            tile = (
                image.transpose(Image.Transpose.ROTATE_270)
                .convert("RGB")
                .resize((576, 768), Image.Resampling.LANCZOS)
            )
        sheet.paste(tile, (i * 576, 40))
        pen.text((i * 576 + 10, 6), f"{label}  /  {frame}", font_size=20, fill="white")
    sheet.save(dest, quality=94)
