from __future__ import annotations

import os
from pathlib import Path
import re
import sys

import numpy as np

from loopengine import rollout

SETTINGS = ("demo_clean", "demo_randomized")
TASKS = (
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size", "click_alarmclock",
    "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block", "handover_mic", "hanging_mug", "lift_pot",
    "move_can_pot", "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad", "open_laptop",
    "open_microwave", "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket", "place_cans_plasticbox",
    "place_container_plate", "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad",
    "place_object_basket", "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe",
    "press_stapler", "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object", "shake_bottle",
    "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two", "stack_bowls_three", "stack_bowls_two",
    "stamp_seal", "turn_switch",
)
SCENES_PER_TASK = 100
EXECUTE_STEPS = 16
EVAL_SEED = 70_007
EPISODES_PER_JOB = 8
WORKERS_PER_GPU = 9
EPISODES_PER_WORKER = 16
RENDER_ERROR = re.compile(r"OIDN Error|cannot create buffer|out of memory|CUDA error|ErrorOutOfDeviceMemory")
AUTHKEY = b"loopengine-robotwin"

ASSET_ID = "robotwin2/aloha_agilex_c50_r500"
ACTION_DIM = 14
IMAGE_COLUMNS = ("head_image", "left_wrist_image", "right_wrist_image")
CODE_ROOT = Path(__file__).resolve().parents[3]


def train_config():

    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as _config
    import openpi.training.optimizer as _optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as _transforms

    cameras = {f"cam_{name}": f"observation.images.cam_{name}" for name in ("high", "left_wrist", "right_wrist")}
    repack = _transforms.RepackTransform(
        {"images": cameras, "state": "observation.state", "actions": "action", "prompt": "prompt"}
    )
    return _config.TrainConfig(
        name="pi05_robotwin",
        model=pi0_config.Pi0Config(pi05=True),
        data=_config.LeRobotAlohaDataConfig(
            repo_id=ASSET_ID,
            adapt_to_pi=False,
            repack_transforms=_transforms.Group(inputs=[repack]),
            base_config=_config.DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1_000, peak_lr=2.5e-5, decay_steps=50_000, decay_lr=2.5e-6),
        batch_size=256,
        num_workers=16,
    )


def training_example(data: dict[str, np.ndarray], row: int) -> dict:

    images = zip(("high", "left_wrist", "right_wrist"), IMAGE_COLUMNS)
    return {
        **{f"observation.images.cam_{cam}": np.transpose(data[column][row], (2, 0, 1)) for cam, column in images},
        "observation.state": np.array(data["state"][row], dtype=np.float32),
        "action": np.array(data["actions"][row], dtype=np.float32),
        "prompt": str(data["prompt"][row]),
    }


def scenes() -> dict:

    import gzip
    import json

    path = Path(os.environ.get("ROBOTWIN_SCENES", Path(__file__).with_name("scenes.json.gz")))
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as stream:
        return json.load(stream)


def jobs(phase: str, out_dir: str | Path, *, noise_seed: int, group_size: int) -> list[dict]:

    out_dir, split = Path(out_dir), "eval" if phase == "eval" else "train"
    rollouts = 1 if phase == "eval" else group_size
    table, result = scenes(), []
    for setting_index, setting in enumerate(SETTINGS):
        for task_index, task in enumerate(TASKS):
            listed = table[setting][split][task][:SCENES_PER_TASK]
            assert len(listed) == SCENES_PER_TASK, f"{setting}/{split}/{task} lists {len(listed)} scenes"
            episodes = [{"trial": scene + SCENES_PER_TASK * k, "reset_state_id": scene, "seed": seed, "instruction": text}
                        for k in range(rollouts) for scene, (seed, text) in enumerate(listed)]
            for start in range(0, len(episodes), EPISODES_PER_JOB):
                name = f"{phase}-{setting_index}-{task_index:02d}-{start:04d}"
                job = {"id": f"{phase}/{setting}/{task}/{start}", "output": str(out_dir / f"{name}.json"),
                       "group": setting, "task": task, "task_id": setting_index * len(TASKS) + task_index,
                       "texture_split": "unseen" if phase == "eval" else "seen", "execute_steps": EXECUTE_STEPS,
                       "episodes": episodes[start : start + EPISODES_PER_JOB], "noise_seed": noise_seed}
                if phase == "collect":
                    job["replay"] = str(out_dir / f"{name}.npz")
                result.append(job)
    return result


def simulator_env() -> dict[str, str]:

    env = {key: value for key, value in os.environ.items() if not key.startswith(("XLA_", "JAX_", "PYTHON", "CUDA_VISIBLE"))}
    env.update(PYTHONPATH=str(CODE_ROOT), ROBOTWIN_ASSET_ORDER=str(Path(__file__).with_name("asset_order.json")),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", ROBOTWIN_SKIP_CAMERAS="front_camera")
    if gl := os.environ.get("ROBOTWIN_GL"):
        env.update(VK_ICD_FILENAMES=f"{gl}/share/vulkan/icd.d/nvidia_icd.json",
                   __EGL_VENDOR_LIBRARY_FILENAMES=f"{gl}/share/glvnd/egl_vendor.d/10_nvidia.json",
                   LD_LIBRARY_PATH=f"{gl}/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", ""))
    return env


def processes(policy_dir: str | Path) -> rollout.Processes:
    python = os.environ["ROBOTWIN_PYTHON"]

    def server(gpu: int, socket: Path) -> rollout.Command:
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
               "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.25"}
        return [sys.executable, "-m", "loopengine.benchmarks.robotwin.policy_server", "--policy", str(policy_dir),
                "--socket", str(socket)], env

    def worker(gpu: int, worker_id: str, jobs_dir: Path, socket: Path) -> rollout.Command:
        env = {**simulator_env(), "ROBOTWIN_NO_CUROBO": "1"}
        command = ["bash", str(CODE_ROOT / "scripts/robotwin/one_gpu.sh"), str(gpu), python, "-m",
                   "loopengine.benchmarks.robotwin.sim_worker", "--jobs-dir", str(jobs_dir), "--socket", str(socket),
                   "--worker-id", worker_id, "--max-episodes", str(EPISODES_PER_WORKER)]
        return command, env

    return rollout.Processes(worker=worker, workers_per_gpu=WORKERS_PER_GPU, server=server, render_error=RENDER_ERROR,
                             stall_seconds=240, max_attempts=8)
