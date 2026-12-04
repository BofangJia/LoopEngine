from __future__ import annotations

import sys

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
import numpy as np
import openpi.shared.normalize as normalize

from loopengine.benchmarks import robotwin

BATCH = 4096


def main(assets_dir: str) -> None:
    config = robotwin.train_config()
    data_config = config.data.create(assets_dir, config.model)
    horizon = config.model.action_horizon
    transforms = [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs]
    meta = LeRobotDatasetMetadata(data_config.repo_id)
    dataset = LeRobotDataset(data_config.repo_id, episodes=list(range(meta.total_episodes)))
    columns = dataset.hf_dataset.select_columns(["observation.state", "action"]).with_format("numpy")
    state = np.asarray(columns["observation.state"], dtype=np.float32)
    action = np.asarray(columns["action"], dtype=np.float32)
    starts, ends = dataset.episode_data_index["from"].numpy(), dataset.episode_data_index["to"].numpy()
    episode_end = np.repeat(ends, ends - starts)
    blank = np.zeros((3, 1, 1), dtype=np.uint8)
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for start in range(0, len(state), BATCH):
        frames = np.arange(start, min(start + BATCH, len(state)))
        chunks = np.minimum(frames[:, None] + np.arange(horizon)[None, :], episode_end[frames, None] - 1)
        out = {"state": [], "actions": []}
        for frame, chunk in zip(frames, chunks):
            item = {**{f"observation.images.{cam}": blank for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
                    "observation.state": state[frame], "action": action[chunk], "prompt": ""}
            for transform in transforms:
                item = transform(item)
            out["state"].append(item["state"])
            out["actions"].append(item["actions"])
        for key in stats:
            stats[key].update(np.stack(out[key]))
    normalize.save(f"{assets_dir}/{robotwin.ASSET_ID}", {key: value.get_statistics() for key, value in stats.items()})


if __name__ == "__main__":
    main(sys.argv[1])
