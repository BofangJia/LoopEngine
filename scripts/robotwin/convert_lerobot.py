from __future__ import annotations

import csv
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import datasets
import h5py
import numpy as np
from PIL import Image

from lerobot.common.datasets.compute_stats import (
    auto_downsample_height_width,
    compute_episode_stats,
    get_feature_stats,
    sample_indices,
)
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.common.datasets.utils import (
    DEFAULT_FEATURES,
    DEFAULT_PARQUET_PATH,
    create_empty_dataset_info,
    get_hf_features_from_features,
    write_episode,
    write_episode_stats,
    write_info,
    write_task,
)

FPS = 50
JPEG_QUALITY = 95
SETTINGS = {"clean": "aloha-agilex_clean_50", "randomized": "aloha-agilex_randomized_500"}
CAMERAS = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
MOTORS = [
    "left_waist", "left_shoulder", "left_elbow", "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate",
    "left_gripper",
    "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate",
    "right_gripper",
]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (14,), "names": [MOTORS]},
    "action": {"dtype": "float32", "shape": (14,), "names": [MOTORS]},
    **{
        f"observation.images.{cam}": {"dtype": "image", "shape": (3, 240, 320), "names": ["channels", "height", "width"]}
        for cam in CAMERAS
    },
    **DEFAULT_FEATURES,
}
HF_FEATURES = get_hf_features_from_features(FEATURES)


def log(msg: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def demo_dir(raw: Path, task: str, setting: str) -> Path:
    return raw / task / SETTINGS[setting]


def plan_one(job):
    raw, task, setting, i, seed = job
    d = demo_dir(raw, task, setting)
    with h5py.File(d / "data" / f"episode{i}.hdf5", "r") as f:
        length = f["joint_action/vector"].shape[0] - 1
    seen = json.load(open(d / "instructions" / f"episode{i}.json"))["seen"]
    return length, seen[int(np.random.default_rng(seed).integers(len(seen)))]


def image_stats(frames: list[np.ndarray]) -> dict:
    idx = sample_indices(len(frames))
    arr = np.stack([auto_downsample_height_width(frames[k].transpose(2, 0, 1)) for k in idx])
    stats = get_feature_stats(arr, axis=(0, 2, 3), keepdims=True)
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


def jpeg(rgb: np.ndarray) -> dict:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return {"bytes": buf.getvalue(), "path": None}


def write_one(job):
    raw, out, ep = job
    with h5py.File(demo_dir(raw, ep["task"], ep["setting"]) / "data" / f"episode{ep['demo']}.hdf5", "r") as f:
        joints = f["joint_action/vector"][()].astype(np.float32)
        frames = {
            cam: [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in f[f"observation/{src}/rgb"][:-1]]
            for cam, src in CAMERAS.items()
        }
    n = ep["length"]
    assert joints.shape == (n + 1, 14), (ep, joints.shape)
    numeric = {
        "observation.state": joints[:-1],
        "action": joints[1:],
        "timestamp": (np.arange(n) / FPS).astype(np.float32),
        "frame_index": np.arange(n),
        "episode_index": np.full(n, ep["episode_index"]),
        "index": np.arange(ep["index_from"], ep["index_from"] + n),
        "task_index": np.full(n, ep["task_index"]),
    }
    table = dict(numeric)
    for cam, imgs in frames.items():
        assert len(imgs) == n and imgs[0].shape == (240, 320, 3), (ep, len(imgs), imgs[0].shape)
        table[f"observation.images.{cam}"] = [jpeg(im) for im in imgs]
    path = out / DEFAULT_PARQUET_PATH.format(episode_chunk=ep["episode_index"] // 1000, episode_index=ep["episode_index"])
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_dict(table, features=HF_FEATURES, split="train").to_parquet(path)
    stats = compute_episode_stats(numeric, FEATURES)
    for cam, imgs in frames.items():
        stats[f"observation.images.{cam}"] = image_stats(imgs)
    return ep["episode_index"], stats


def main(raw_root: str, out_root: str, workers: int = 48) -> None:
    raw, out, settings = Path(raw_root) / "demos", Path(out_root), "clean,randomized"
    csv_path = Path(__file__).with_name("files.csv")
    assert not (out / "meta" / "info.json").exists(), f"{out} already holds a dataset"
    rows = list(csv.DictReader(open(csv_path)))
    counts = {"clean": "clean_episodes", "randomized": "rand_episodes"}
    demos = [
        (r["task"], s, i)
        for s in settings.split(",")
        for r in sorted(rows, key=lambda r: r["task"])
        for i in range(int(r[counts[s]]))
    ]
    log(f"planning {len(demos)} episodes")
    with Pool(workers) as pool:
        planned = pool.map(
            plan_one, [(raw, t, s, i, 1_000_003 * k + 17) for k, (t, s, i) in enumerate(demos)], chunksize=16
        )

    task_index: dict[str, int] = {}
    episodes, offset = [], 0
    for k, ((t, s, i), (length, instruction)) in enumerate(zip(demos, planned)):
        task_index.setdefault(instruction, len(task_index))
        episodes.append(dict(episode_index=k, task=t, setting=s, demo=i, length=length,
                             instruction=instruction, task_index=task_index[instruction], index_from=offset))
        offset += length
    out.mkdir(parents=True, exist_ok=True)
    json.dump(episodes, open(out / "conversion_plan.json", "w"))
    log(f"{len(episodes)} episodes, {offset} frames, {len(task_index)} distinct instructions")

    stats = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for done, (k, s) in enumerate(pool.imap_unordered(write_one, [(raw, out, ep) for ep in episodes]), 1):
            stats[k] = s
            if done % 500 == 0 or done == len(episodes):
                log(f"wrote {done}/{len(episodes)} episodes ({(time.time() - t0) / 60:.1f} min)")

    for instruction, ti in task_index.items():
        write_task(ti, instruction, out)
    for ep in episodes:
        write_episode({"episode_index": ep["episode_index"], "tasks": [ep["instruction"]], "length": ep["length"]}, out)
        write_episode_stats(ep["episode_index"], stats[ep["episode_index"]], out)
    info = create_empty_dataset_info(CODEBASE_VERSION, FPS, "aloha", FEATURES, use_videos=False)
    info.update(total_episodes=len(episodes), total_frames=offset, total_tasks=len(task_index),
                total_chunks=(len(episodes) + 999) // 1000, splits={"train": f"0:{len(episodes)}"})
    write_info(info, out)
    log("CONVERT_DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))
