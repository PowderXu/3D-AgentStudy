"""Freeze and tile every modeling view without consulting labels, RoomPlan or review files."""

from scan import inputs, train, write, split_hash, digest
from pathlib import Path
from PIL import Image, ImageDraw

work = Path("jobs/survey/work")
work.mkdir(parents=True, exist_ok=False)
poses, ks, photos = inputs()
manifest = {}
for i in range(0, len(train), 4):
    page = Image.new("RGB", (1152, 1536))
    for k, path in enumerate(photos[i : i + 4]):
        im = Image.open(path).transpose(Image.Transpose.ROTATE_270).resize((576, 768))
        pen = ImageDraw.Draw(im)
        pen.rectangle((0, 0, 46, 29), fill="black")
        pen.text((2, 1), str(train[i + k]), font_size=21, fill="white")
        page.paste(im, (k % 2 * 576, k // 2 * 768))
    dst = work / f"page{i//4:02}.jpg"
    page.save(dst, quality=95)
    manifest[dst.name] = dict(frames=train[i : i + 4], sha=digest(dst))
(work / "task.txt").write_text((Path(__file__).resolve().parents[1] / "prompts/survey.txt").read_text())
write(
    "run/inputs.json",
    dict(split=split_hash, frames=train, files=manifest, task_sha=digest(work / "task.txt")),
)
