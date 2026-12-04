from __future__ import annotations

_CLI_HELP = "Build the RoboTwin scene list: per (setting, task), the first seeds whose scene RoboTwin's expert solves.\n\nTraining scenes are drawn from seed 1,000,000 with the seen textures, evaluation scenes from 4,300,000 with the\nunseen ones (the official protocol's evaluation seed range). Each accepted scene gets one seen and one unseen\ninstruction, reproducible from its seed. The expert needs cuRobo. The paper's runs used the list shipped as\nloopengine/benchmarks/robotwin/scenes.json.gz, built this way, with the few scenes that hung one machine's renderer\nreplaced by the next accepted seed; rebuilding is only needed for a new protocol.\n\n    python scripts/robotwin/build_scenes.py build <cache dir> <output .json.gz> [--gpu N] [--processes P]\n\nThe cache holds one resumable JSONL per (setting, split, task) with a row per attempted seed.\n"

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess

from loopengine.benchmarks import robotwin

SPLITS = {"train": (1_000_000, "seen"), "eval": (4_300_000, "unseen")}


def check(task: str, setting: str, split: str, out: Path) -> None:

    from loopengine.benchmarks.robotwin import scene

    start, texture = SPLITS[split]
    rows = [json.loads(line) for line in open(out)] if out.exists() else []
    accepted, seed = sum(r["status"] == "accepted" for r in rows), rows[-1]["seed"] + 1 if rows else start
    scene.enter_robotwin()
    args, env = scene.task_args(task, setting, texture), scene.make_env(task)
    with open(out, "a") as stream:
        while accepted < robotwin.SCENES_PER_TASK:
            status, info = scene.expert_check(env, args, seed)
            row = {"seed": seed, "status": status}
            if status == "accepted":
                row.update(info=info, instructions=scene.episode_instructions(task, info, seed))
                accepted += 1
            stream.write(json.dumps(row, default=str) + "\n")
            stream.flush()
            seed += 1
            if status.startswith("error"):
                env.close_env(clear_cache=True)
                env = scene.make_env(task)


def build(cache: Path, output: Path, gpu: int, processes: int) -> None:
    jobs = [(task, setting, split) for setting in robotwin.SETTINGS for split in SPLITS for task in robotwin.TASKS]
    env = robotwin.simulator_env()

    def run(job: tuple[str, str, str]) -> None:
        out = cache / job[1] / job[2] / f"{job[0]}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["bash", str(robotwin.CODE_ROOT / "scripts/robotwin/one_gpu.sh"), str(gpu),
                        os.environ["ROBOTWIN_PYTHON"], __file__, "check", *job, str(out)], env=env, check=True)

    with ThreadPoolExecutor(processes) as pool:
        list(pool.map(run, jobs))
    scenes = {setting: {split: {} for split in SPLITS} for setting in robotwin.SETTINGS}
    for task, setting, split in jobs:
        rows = [json.loads(line) for line in open(cache / setting / split / f"{task}.jsonl")]
        texture = SPLITS[split][1]
        scenes[setting][split][task] = [[r["seed"], r["instructions"][texture]] for r in rows if r["status"] == "accepted"]
    with gzip.open(output, "wt") as stream:
        json.dump(scenes, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=_CLI_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("cache", type=Path)
    build_parser.add_argument("output", type=Path)
    build_parser.add_argument("--gpu", type=int, default=0)
    build_parser.add_argument("--processes", type=int, default=8)
    check_parser = commands.add_parser("check")
    for name in ("task", "setting", "split"):
        check_parser.add_argument(name)
    check_parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        check(args.task, args.setting, args.split, args.out)
    else:
        build(args.cache, args.output, args.gpu, args.processes)
