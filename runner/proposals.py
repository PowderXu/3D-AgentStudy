"""Unprompted, category-free region proposals on the verified scan RGBs."""

from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from scan import train, inputs, digest, write
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

import os

checkpoint = Path(os.environ["SAM2_CHECKPOINT"])


def backbone():
    assert digest(checkpoint) == "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
    return build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(checkpoint), device="cuda")


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def main():
    folder = Path("run/auto")
    folder.mkdir(exist_ok=True)
    photos = inputs()[2]
    net = SAM2AutomaticMaskGenerator(
        backbone(),
        points_per_side=22,
        points_per_batch=48,
        pred_iou_thresh=0.73,
        stability_score_thresh=0.88,
        box_nms_thresh=0.76,
    )
    report = {}
    for f, p in zip(train, photos):
        dst = folder / f"{f}.npz"
        if not dst.exists():
            image = Image.open(p).transpose(Image.Transpose.ROTATE_270).resize((768, 1024))
            regions = net.generate(np.asarray(image))
            masks = []
            scores = []
            for r in regions:
                if r["area"] < 64:
                    continue
                mask = cv2.resize(
                    r["segmentation"].astype("uint8"), (384, 512), interpolation=cv2.INTER_NEAREST
                )
                masks.append(np.packbits(mask, axis=1))
                scores.append([r["predicted_iou"], r["stability_score"]])
            np.savez_compressed(dst, masks=np.array(masks), scores=np.array(scores))
        with np.load(dst) as r:
            report[f] = len(r["masks"])
        print(f, report[f])
    write(folder / "counts.json", report)
    print("regions", sum(report.values()), "peak", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
