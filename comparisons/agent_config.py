"""Prepare a separate, pinned config for a preflight. Never launch a model or touch user settings."""

import argparse
import hashlib
import json
from pathlib import Path

# These paths belong to the upstream checkouts listed in RESEARCH_PLAN.md.
PRESETS = {
    "games": ("games.json", "c750300d1ad1b8e2299ddc1e28812e4689d4595d819e9ff8510f6cb2014bd8c2"),
    "aha3d": (
        "configs/run.gpt-6.3-astra.example.json",
        "52815b99a274a542fc0d92525052ee098eae31397f22dab6ab26d3e7bfc202d5",
    ),
}


def adapt(system, raw):
    if hashlib.sha256(raw).hexdigest() != PRESETS[system][1]:
        raise ValueError("Unknown upstream preset. Inspect every model and effort setting first.")
    config = json.loads(raw)
    if system == "games":
        for stage in ("background_refinement", "object_refinement", "object_completion", "appearance_refinement"):
            config[stage]["model"] = "gpt-6.3-astra"
        # AppearanceRefiner only accepts CPU and OptiX. Initialization has a separate CLI flag.
        config["appearance_refinement"]["render_device"] = "CPU"
    else:
        geometry = config["geometry"]
        geometry["source_inventory_reasoning_effort"] = "high"
        geometry["small_object_reasoning_effort"] = "high"
        geometry["merge_reasoning_effort"] = "high"
        geometry["shell_stage"]["review_reasoning_effort"] = "high"
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=PRESETS)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.checkout.resolve()):
        parser.error("Place the adapted file outside the upstream checkout")
    raw = (args.checkout / PRESETS[args.system][0]).read_bytes()
    config = adapt(args.system, raw)
    with args.output.open("x") as stream:
        json.dump(config, stream, indent=2, allow_nan=False)
    print(args.system, hashlib.sha256(args.output.read_bytes()).hexdigest(), "config only")
