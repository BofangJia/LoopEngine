from __future__ import annotations

_CLI_HELP = "RoboTwin rollout worker (RoboTwin environment, Python 3.10): claims jobs and runs their episodes against the\npolicy server of its GPU.\n\nThe episode loop is RoboTwin's script/eval_policy.py with its pi05 deploy policy: a decision reads the head and\nwrist RGB frames (240x320) and the 14-D joint vector, the policy returns a 50 x 14 chunk of absolute joint targets,\nand the job's first ``execute_steps`` of them are executed with take_action(qpos) unless the task succeeds or\nreaches its step limit first. Frames are rendered only when a decision needs them.\n\n    python -m loopengine.benchmarks.robotwin.sim_worker --jobs-dir D --socket S --worker-id ID --max-episodes N\n"

import argparse
from multiprocessing.connection import Client
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from loopengine import replay, rollout
from loopengine.benchmarks.robotwin import AUTHKEY, IMAGE_COLUMNS, scene

CAMERAS = dict(zip(IMAGE_COLUMNS, ("head_camera", "left_camera", "right_camera")))


def log(message: str) -> None:
    print(rollout.stamp(), message, flush=True)


def run_episode(env, args: dict, client, job: dict, episode: dict, index: int) -> tuple[bool, int, list[dict]]:
    scene.setup_scene(env, args, episode["seed"], index)
    scene.set_check_state(env)
    steps, decision = [], 0
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        obs = env.get_obs()
        frames = {column: np.ascontiguousarray(obs["observation"][camera]["rgb"], dtype=np.uint8)
                  for column, camera in CAMERAS.items()}
        state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
        client.send({**frames, "state": state, "prompt": episode["instruction"], "noise_seed": job["noise_seed"],
                     "noise_keys": (job["task_id"], episode["trial"], decision)})
        reply = client.recv()
        if "error" in reply:
            raise RuntimeError(f"policy server: {reply['error']}")
        chunk = np.asarray(reply["actions"], dtype=np.float32)
        executed = 0
        for action in chunk[: min(job["execute_steps"], env.step_lim - env.take_action_cnt)]:
            env.take_action(action, action_type="qpos")
            executed += 1
            if env.eval_success:
                break
        log(f"decision {decision} at step {env.take_action_cnt}")
        if "replay" in job:
            steps.append({**frames, "state": state, "actions": chunk, "prompt": episode["instruction"], "executed": executed})
        decision += 1
    success, length = bool(env.eval_success), int(env.take_action_cnt)
    env.close_env(clear_cache=(index + 1) % 5 == 0)
    return success, length, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_HELP)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--max-episodes", type=int, default=16)
    args = parser.parse_args()
    scene.enter_robotwin()
    for _ in range(360):
        try:
            client = Client(args.socket, authkey=AUTHKEY)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(5)
    else:
        raise RuntimeError(f"no policy server at {args.socket}")
    env_key, env, task_args, episodes_done = None, None, None, 0
    while episodes_done < args.max_episodes:
        job = rollout.claim(Path(args.jobs_dir), args.worker_id)
        if job is None:
            log("no unclaimed jobs left")
            return
        log(f"JOB_START {job['id']}")
        try:
            if env_key != (job["task"], job["group"], job["texture_split"]):
                env_key = (job["task"], job["group"], job["texture_split"])
                env, task_args = scene.make_env(job["task"]), scene.task_args(*env_key)
            rows, trials = [], []
            for k, episode in enumerate(job["episodes"]):
                success, length, steps = run_episode(env, task_args, client, job, episode, episodes_done + k)
                rows += replay.rollout_rows(steps, task_id=job["task_id"], episode_id=episode["trial"],
                                            reset_state_id=episode["reset_state_id"], success=success)
                trials.append({"group": job["group"], "task_id": job["task_id"], "trial": episode["trial"],
                               "reset_state_id": episode["reset_state_id"], "seed": episode["seed"],
                               "success": success, "steps": length})
                log(f"{job['group']}/{job['task']} seed {episode['seed']}: {'success' if success else 'failure'} "
                    f"after {length} steps")
            if "replay" in job:
                replay.save(job["replay"], rows, IMAGE_COLUMNS)
            log(f"JOB_END {job['id']}")
            rollout.write_json(job["output"], {"trials": trials})
        except Exception:
            log(f"JOB_ERROR {job['id']}\n{traceback.format_exc()}")
            os.remove(job["_claim"])
            sys.exit(4)
        episodes_done += len(job["episodes"])
    log(f"recycling after {episodes_done} episodes")
    sys.exit(3)


if __name__ == "__main__":
    main()
