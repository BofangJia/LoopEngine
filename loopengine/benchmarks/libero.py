from __future__ import annotations

_CLI_HELP = "LIBERO: the 40 tasks of the Spatial, Object, Goal and Long suites with 50 initial conditions per task.\n\nA collection deploys the policy K times from every initial condition, an evaluation once from each with a fixed\nnoise seed. Episodes follow OpenPI's LIBERO setup: 10 settling steps with a no-op action, 256x256 renders resized\nto 224x224, the first 5 actions of every 10-action chunk executed, and the suite step limits of OpenVLA-OFT.\n\nRollout worker (OpenPI environment with LIBERO installed; started by loopengine.rollout):\n    python -m loopengine.benchmarks.libero --policy DIR --jobs-dir DIR --worker-id ID --gpu N\n"

import argparse
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from loopengine import replay, rollout

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS_PER_SUITE = 10
INITIAL_STATES = 50
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SETTLE_STEPS = 10
EXECUTE_STEPS = 5
RENDER_SIZE, IMAGE_SIZE = 256, 224
NO_OP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
EVAL_SEED = 70_007
TRIALS_PER_JOB = 8
WORKERS_PER_GPU = 4

ASSET_ID = "physical-intelligence/libero"
ACTION_DIM = 7
IMAGE_COLUMNS = ("image", "wrist_image")


def train_config():
    from openpi.training import config as _config

    return _config.get_config("pi05_libero")


def training_example(data: dict[str, np.ndarray], row: int) -> dict:

    return {
        "image": np.array(data["image"][row]),
        "wrist_image": np.array(data["wrist_image"][row]),
        "state": np.array(data["state"][row], dtype=np.float32),
        "actions": np.array(data["actions"][row], dtype=np.float32),
        "prompt": str(data["prompt"][row]),
    }


def jobs(phase: str, out_dir: str | Path, *, noise_seed: int, group_size: int) -> list[dict]:

    out_dir = Path(out_dir)
    rollouts = 1 if phase == "eval" else group_size
    trials = [state + INITIAL_STATES * k for k in range(rollouts) for state in range(INITIAL_STATES)]
    result = []
    for suite_index, suite in enumerate(SUITES):
        for task in range(TASKS_PER_SUITE):
            for start in range(0, len(trials), TRIALS_PER_JOB):
                name = f"{phase}-{suite_index}-{task:02d}-{start:04d}"
                job = {"id": f"{phase}/{suite}/task-{task}/{start}", "output": str(out_dir / f"{name}.json"),
                       "group": suite, "task": task, "task_id": suite_index * TASKS_PER_SUITE + task,
                       "trials": trials[start : start + TRIALS_PER_JOB], "noise_seed": noise_seed}
                if phase == "collect":
                    job["replay"] = str(out_dir / f"{name}.npz")
                result.append(job)
    return result


def processes(policy_dir: str | Path) -> rollout.Processes:
    def worker(gpu: int, worker_id: str, jobs_dir: Path, _socket: Path) -> rollout.Command:
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
               "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.2", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
               "MUJOCO_EGL_DEVICE_ID": str(gpu), "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
        command = [sys.executable, "-m", "loopengine.benchmarks.libero", "--policy", str(policy_dir),
                   "--jobs-dir", str(jobs_dir), "--worker-id", worker_id, "--gpu", str(gpu)]
        return command, env

    return rollout.Processes(worker=worker, workers_per_gpu=WORKERS_PER_GPU)




def _write_libero_config() -> None:

    import importlib.util

    import yaml

    config = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser() / "config.yaml"
    if config.is_file():
        return
    root = Path(importlib.util.find_spec("libero").submodule_search_locations[0]) / "libero"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"), "init_states": str(root / "init_files"),
        "datasets": str(root.parent / "datasets"), "assets": str(root / "assets"),
    }))


def _axis_angle(quat: np.ndarray) -> np.ndarray:

    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _observation(obs: dict) -> dict:

    from PIL import Image

    def image(key: str) -> np.ndarray:
        return np.asarray(Image.fromarray(np.ascontiguousarray(obs[key][::-1, ::-1])).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))

    state = np.concatenate([obs["robot0_eef_pos"], _axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return {"image": image("agentview_image"), "wrist_image": image("robot0_eye_in_hand_image"),
            "state": state.astype(np.float32)}


def _make_env(task, gpu: int):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RENDER_SIZE, camera_widths=RENDER_SIZE,
                             render_gpu_device_id=gpu)
    env.seed(0)
    env.reset()
    env.env.hard_reset = False
    return env


def _reset(env, initial_state: np.ndarray) -> dict:
    env.seed(0)
    env.reset()
    for robot in env.robots:
        robot.gripper.current_action = np.zeros(robot.gripper.dof)
    return env.set_init_state(initial_state)


def run_episode(env, initial_state, max_steps: int, prompt: str, sample, record: bool) -> tuple[bool, int, list[dict]]:

    obs = _reset(env, initial_state)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(NO_OP)
    steps, success, t, decision = [], False, 0, 0
    while t < max_steps and not success:
        observation = _observation(obs)
        chunk = sample(observation, decision)
        executed = 0
        for action in chunk[: min(EXECUTE_STEPS, max_steps - t)]:
            obs, _, done, _ = env.step(np.asarray(action, np.float32).tolist())
            executed += 1
            t += 1
            if done:
                success = True
                break
        if record:
            steps.append({**observation, "actions": chunk, "prompt": prompt, "executed": executed})
        decision += 1
    return success, t, steps


def _log(message: str) -> None:
    print(rollout.stamp(), message, flush=True)


def work(args: argparse.Namespace) -> None:
    _write_libero_config()
    from libero.libero import benchmark

    from loopengine import policy

    config = train_config()
    pi = policy.load_policy(config, args.policy)
    shape = (config.model.action_horizon, config.model.action_dim)
    suites = benchmark.get_benchmark_dict()
    task_key, env = None, None
    jobs_dir = Path(args.jobs_dir)
    while (job := rollout.claim(jobs_dir, args.worker_id)) is not None:
        _log(f"JOB_START {job['id']}")
        try:
            suite = suites[job["group"]]()
            task = suite.get_task(job["task"])
            if task_key != (job["group"], job["task"]):
                if env is not None:
                    env.close()
                env, task_key = _make_env(task, args.gpu), (job["group"], job["task"])
            initial_states = suite.get_task_init_states(job["task"])
            rows, trials = [], []
            for trial in job["trials"]:
                def sample(observation: dict, decision: int) -> np.ndarray:
                    example = {"observation/image": observation["image"], "observation/wrist_image": observation["wrist_image"],
                               "observation/state": observation["state"], "prompt": task.language}
                    return policy.sample_actions(pi, example, policy.noise(job["noise_seed"], (job["task_id"], trial, decision), shape))

                reset_state = trial % INITIAL_STATES
                success, steps, decisions = run_episode(env, initial_states[reset_state], MAX_STEPS[job["group"]],
                                                        task.language, sample, record="replay" in job)
                rows += replay.rollout_rows(decisions, task_id=job["task_id"], episode_id=trial,
                                            reset_state_id=reset_state, success=success)
                trials.append({"group": job["group"], "task_id": job["task_id"], "trial": trial,
                               "reset_state_id": reset_state, "success": success, "steps": steps})
                _log(f"{job['group']} task {job['task']} trial {trial}: {'success' if success else 'failure'} after {steps} steps")
            if "replay" in job:
                replay.save(job["replay"], rows, IMAGE_COLUMNS)
            _log(f"JOB_END {job['id']}")
            rollout.write_json(job["output"], {"trials": trials})
        except Exception:
            _log(f"JOB_ERROR {job['id']}\n{traceback.format_exc()}")
            os.remove(job["_claim"])
            sys.exit(4)
    _log("no unclaimed jobs left")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=_CLI_HELP)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    work(parser.parse_args())
