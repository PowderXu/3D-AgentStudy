"""Package a private answer key and separate offline, method-blind HTML assignments."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import secrets
import tarfile

from blind_sample import BASE, select

ROOT = BASE / "replicate-01"
PRIVATE = ROOT / "private"

# Identification only. Do not disclose the expected color, material, shape or outcome.
TARGETS = """
柜底踢脚板 电视机 电视连接线 杯子下的碟子 扶手椅
椅子 椅子 椅子 椅子 椅子
椅子 椅子 椅子 椅子 盆栽
盆栽 盆栽 盆栽 蕨叶 花瓶中的配叶
顶部织物 走线槽 百叶窗 会议桌 线盒翻盖
踢脚板 窗框与窗户 百叶窗 百叶窗 沙发
靠垫 靠垫 沙发 靠垫 靠垫
扶手椅 扶手椅 腰枕 花枝 床头板
被子 床尾毯 枕头 枕头 枕套
枕套 靠垫 靠垫 靠垫 台灯
电视柜 椅子 椅子 花枝 饮料托盘
暖气管 沙发搭毯 地毯 窗户 会议桌
窗帘 挂画 烛台 餐椅 餐桌
窗帘 靠垫 光盘盒 盛物碗 百叶窗
茶几 入户门 沙发 沙发 椅子
盆栽 蕨叶 饮料托盘 水杯 靠垫
靠垫 靠垫 靠垫 床单 枕头
枕头 枕套 电线 电视机 被子
收纳篮 百叶窗 桌旗 光盘盒 浴缸侧板
靠垫
""".split()


def order_for(cases, seed, demo):
    rng = random.Random(seed)
    unique = list(range(len(cases)))
    if not demo:
        rng.shuffle(unique)
    # Re-present a subset only after a gap of at least 20 other tasks.
    repeated = set() if demo else set(rng.sample(unique[:65], 10))
    tasks = []
    for idx in unique:
        methods = list("PGS" if cases[idx]["draft"] == "P" else "NBU")
        rng.shuffle(methods)
        tasks.append(dict(case=idx, methods=methods, repeat=False))
    for idx in sorted(repeated):
        first = next(i for i, task in enumerate(tasks) if task["case"] == idx)
        methods = tasks[first]["methods"][:]
        rng.shuffle(methods)
        if methods == tasks[first]["methods"]:
            methods = methods[1:] + methods[:1]
        tasks.insert(
            rng.randrange(first + 21, len(tasks) + 1), dict(case=idx, methods=methods, repeat=True)
        )
    return tasks


def pack(demo, rater):
    sample = json.loads((ROOT / "sample.json").read_text())
    if sample != select():
        raise ValueError("Sample or source data changed")
    if demo:
        cases = [dict(draft="P")] * 2
        archives = ["demo.tar"]
    else:
        cases = sample["cases"]
        archives = [f"tiles{i}.tar" for i in range(9)]
    images, regions = {}, {}
    for name in archives:
        with tarfile.open(PRIVATE / name) as f:
            for item in f:
                payload = f.extractfile(item).read()
                if item.name == "regions.json":
                    regions.update(json.loads(payload))
                elif item.name.endswith(".webp") and item.name not in images:
                    if payload[:4] != b"RIFF" or payload[8:12] != b"WEBP":
                        raise ValueError("Invalid image")
                    images[item.name] = base64.b64encode(payload).decode()
                else:
                    raise ValueError("Duplicate or unexpected tile")
    if len(images) != len(cases) * 12 or len(regions) != len(cases) * 3:
        raise ValueError("Incomplete trial")
    key = PRIVATE / (rater + ".json")
    seed = json.loads(key.read_text())["seed"] if key.exists() else secrets.randbits(128)
    tasks = order_for(cases, seed, demo)
    trials = []
    for task in tasks:
        views = []
        for frame in range(3):
            name = f"{task['case']}-{frame}"
            tiles = [images[f"{name}-{k}.webp"] for k in ["R", *task["methods"]]]
            views.append(dict(region=regions[name], tiles=tiles))
        trials.append(views)
    identity = hashlib.sha256(json.dumps([rater, trials]).encode()).hexdigest()[:20]
    names = ["茶几", "陶罐"] if demo else TARGETS
    if len(names) != len(cases):
        raise ValueError("Missing target label")
    bundle = dict(id=identity, demo=demo, trials=trials, targets=[names[t["case"]] for t in tasks])
    secret = dict(id=identity, seed=seed, tasks=tasks, demo=demo)
    if key.exists() and json.loads(key.read_text()) != secret:
        raise ValueError("Cannot overwrite a different assignment")
    page = Path(__file__).with_name("blind.html").read_text().replace("__TRIALS__", json.dumps(bundle))
    key.write_text(json.dumps(secret))
    path = ROOT / (rater + ".html")
    path.write_text(page)
    print(path, len(tasks), identity)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--demo", action="store_true")
    args = cli.parse_args()
    if args.demo:
        pack(True, "preview")
    else:
        for rater in ("rater-01", "rater-02", "rater-03"):
            pack(False, rater)
