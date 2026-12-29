"""Mounted as utils.data_imaginarium in the isolated Fire3D run. No ground-truth labels."""
import json
from pathlib import Path

import numpy as np
from utils.project import downsample_all, project_depth_to_points, project_depth_to_world_patch_geometry_with_instance_mask
from utils.transforms import point_normalize


def load_imaginarium_data(data_root):
    folder = Path(data_root)
    record = json.loads((folder / "frames.json").read_text())
    return [dict(**record, path=folder / "clip.npz")]


def read_clip(record):
    with np.load(record["path"], allow_pickle=False) as clip:
        rgb = clip["rgb"].astype(np.float32) / 255
        z = clip["mm"].astype(np.float32) / 1000
        k, poses = clip["k"], clip["c2w"]
    n = len(record["frames"])
    if (rgb.shape != (n, 512, 384, 3) or rgb.shape[:3] != z.shape
            or k.shape != (n, 3, 3) or poses.shape != (n, 3, 4)):
        raise ValueError("Inconsistent modeling clip")
    return rgb, z, k, poses


def get_inference_data(data_list, idx, image_downsample):
    record = data_list[idx]
    rgb, z, k, poses = read_clip(record)
    points, colors = project_depth_to_points(rgb, z, k, poses, downsample=image_downsample)
    points, norm = point_normalize(points)
    return dict(points=points, points_rgbs=colors, rgbs=rgb, data_name=record["scene_id"],
                preprocess_transform=norm, intrinsics=k, c2ws=poses, height=512, width=384,
                depths=z, camera_pose_override=None)


def reconstruction(args, manifest, scene, dataset_root):
    if not args.perception_result_dir:
        raise ValueError("Require predicted perception")
    record, = load_imaginarium_data(dataset_root)
    if record["scene_id"] != scene["scene_id"] or len(record["frames"]) != scene["num_frames"]:
        raise ValueError("Unexpected capture or frame count")
    rgb, z, k, poses = read_clip(record)
    rgb, z, _, k, h, w = downsample_all(rgb, z, None, k, 512, 384, factor=2)
    stride = 16 // int(args.dino_upsample)
    # Only the geometry is consumed. apply_perception_conditioning supplies all instance IDs.
    points, _, _, _ = project_depth_to_world_patch_geometry_with_instance_mask(
        z, k, poses, np.full_like(z, -1, dtype=np.int32), downsample=stride
    )
    points, norm = point_normalize(points.reshape(-1, 3).astype(np.float32))
    return dict(manifest=manifest, scene=scene, dataset_root=dataset_root, rgb_frames_dir=str(dataset_root),
                rgbs=rgb, all_points=points, norm_transform=norm, feature_stride=stride,
                image_height=h, image_width=w, num_frames=len(rgb), camera_pose_override=None)
