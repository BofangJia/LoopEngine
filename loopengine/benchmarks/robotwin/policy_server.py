from __future__ import annotations

_CLI_HELP = 'pi0.5 policy server of one GPU for the RoboTwin simulator workers (OpenPI environment).\n\nA request carries the three 240x320 RGB frames, the 14-D joint state, the instruction and the noise identity of\nthe decision; the reply is the 50 x 14 chunk of absolute joint targets. One thread runs the CPU input transforms\nahead and two threads answer independent batch-one requests, so the GPU stays busy without batching requests.\n\n    python -m loopengine.benchmarks.robotwin.policy_server --policy DIR --socket PATH\n'

import argparse
from multiprocessing.connection import Listener
import os
from pathlib import Path
import queue
import threading

import numpy as np

from loopengine import policy
from loopengine.benchmarks import robotwin


def example(request: dict) -> dict:
    cameras = zip(("cam_high", "cam_left_wrist", "cam_right_wrist"), robotwin.IMAGE_COLUMNS)
    return {"images": {cam: np.transpose(request[column], (2, 0, 1)) for cam, column in cameras},
            "state": request["state"], "prompt": request["prompt"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_HELP)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()

    config = robotwin.train_config()
    pi = policy.load_policy(config, args.policy)
    print(f"loaded {args.policy}; compiling", flush=True)
    shape = (config.model.action_horizon, config.model.action_dim)

    def sample(inputs: dict, request: dict) -> np.ndarray:
        return policy.sample_prepared(pi, inputs, policy.noise(request["noise_seed"], request["noise_keys"], shape))

    blank = {**dict.fromkeys(robotwin.IMAGE_COLUMNS, np.zeros((240, 320, 3), np.uint8)), "state": np.zeros(14, np.float32),
             "prompt": "warm up", "noise_seed": 0, "noise_keys": (0,)}
    sample(policy.prepare(pi, example(blank)), blank)

    received: queue.Queue = queue.Queue()
    prepared: queue.Queue = queue.Queue(maxsize=2)

    def receive(connection) -> None:
        try:
            while True:
                received.put((connection, connection.recv()))
        except (EOFError, ConnectionResetError, OSError):
            pass

    def prepare() -> None:
        while True:
            connection, request = received.get()
            try:
                prepared.put((connection, request, policy.prepare(pi, example(request)), None))
            except Exception as exc:
                prepared.put((connection, request, None, f"{type(exc).__name__}: {exc}"))

    def respond() -> None:
        while True:
            connection, request, inputs, error = prepared.get()
            try:
                if error is not None:
                    raise ValueError(error)
                reply = {"actions": sample(inputs, request)}
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                connection.send(reply)
            except OSError:
                pass

    threading.Thread(target=prepare, daemon=True).start()
    for _ in range(2):
        threading.Thread(target=respond, daemon=True).start()
    Path(args.socket).unlink(missing_ok=True)
    listener = Listener(args.socket, authkey=robotwin.AUTHKEY)
    Path(f"{args.socket}.ready").write_text(str(os.getpid()))
    print(f"serving {args.policy} on {args.socket}", flush=True)
    while True:
        threading.Thread(target=receive, args=(listener.accept(),), daemon=True).start()


if __name__ == "__main__":
    main()
