from __future__ import annotations

_CLI_HELP = 'LoopEngine (paper Algorithm S1): for k = 0, ..., T-1, deploy pi_k to collect D_k and train pi_{k+1} from it.\nEvery pi_k is evaluated; evaluation only measures and never changes training.\n\n    python -m loopengine.loop --benchmark libero --policy <SFT checkpoint step dir> --rounds 10 --run <dir> --gpus 0,1\n\nRun directory:\n    rounds/<k>/collect/   D_k: a rollout file (.npz) and a summary (.json) per job, summary.json of the round\n    rounds/<k>/eval/      pi_k on the evaluation conditions: job summaries and summary.json\n    policies/<k>/         pi_k for k >= 1: params/, assets/, metrics.jsonl, train.json (written last)\nThe collection of a round and the evaluation of its policy run in one rollout session. Rerunning the same command\nresumes an interrupted run: finished jobs and trained policies are kept.\n'

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from loopengine import benchmarks, rollout
from loopengine.config import add_arguments, from_arguments, to_arguments


def summarize(results: list[dict]) -> dict:
    trials = sorted((trial for result in results for trial in result["trials"]), key=lambda t: (t["task_id"], t["trial"]))
    groups: dict[str, list[int]] = {}
    for trial in trials:
        counts = groups.setdefault(trial["group"], [0, 0])
        counts[0] += int(trial["success"])
        counts[1] += 1
    successes = sum(int(trial["success"]) for trial in trials)
    return {
        "success_rate": successes / len(trials), "successes": successes, "episodes": len(trials),
        "groups": {group: {"success_rate": s / n, "successes": s, "episodes": n} for group, (s, n) in groups.items()},
        "trials": trials,
    }


def run(args: argparse.Namespace) -> None:
    bench = benchmarks.get(args.benchmark)
    cfg = from_arguments(args)
    run_dir = Path(args.run).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    work_dir = Path(args.work_dir or run_dir / "work").resolve()
    gpus = [int(gpu) for gpu in args.gpus.split(",")]
    policy_dir = Path(args.policy).resolve()
    step = args.step if args.step is not None else int(policy_dir.name)

    for k in range(args.rounds + 1):
        round_dir, next_policy = run_dir / "rounds" / f"{k:03d}", run_dir / "policies" / f"{k + 1:03d}"
        collect = k < args.rounds and not (next_policy / "train.json").is_file()
        phases = {"eval": bench.EVAL_SEED} | ({"collect": args.seed + 17 * step} if collect else {})
        phases = {phase: seed for phase, seed in phases.items() if not (round_dir / phase / "summary.json").is_file()}
        jobs = [job for phase in ("collect", "eval") if phase in phases
                for job in bench.jobs(phase, round_dir / phase, noise_seed=phases[phase], group_size=cfg.group_size)]
        if jobs:
            print(f"[loopengine] round {k}: {', '.join(phases)} with {policy_dir} (step {step})", flush=True)
            results = rollout.run_jobs(jobs, bench.processes(policy_dir), work_dir=work_dir / f"{k:03d}", gpus=gpus)
            for phase in phases:
                summary = summarize([results[job["id"]] for job in jobs if job["id"].startswith(f"{phase}/")])
                rollout.write_json(round_dir / phase / "summary.json", summary)
                print(f"[loopengine] round {k} {phase}: {summary['success_rate']:.4f} over {summary['episodes']} "
                      f"episodes {json.dumps({g: round(v['success_rate'], 4) for g, v in summary['groups'].items()})}",
                      flush=True)
        if k == args.rounds:
            break
        if not (next_policy / "train.json").is_file():
            previous = ["--previous-rollouts", str(run_dir / "rounds" / f"{k - 1:03d}" / "collect")] if k > 0 else []
            command = [sys.executable, "-m", "loopengine.train", "--benchmark", args.benchmark, "--policy", str(policy_dir),
                       "--step", str(step), "--rollouts", str(round_dir / "collect"), *previous, "--round", str(k),
                       "--seed", str(args.seed), "--output", str(next_policy), *to_arguments(cfg)]
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": args.gpus,
                   "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}
            subprocess.run(command, env=env, check=True)
        policy_dir, step = next_policy, json.loads((next_policy / "train.json").read_text())["step"]


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, choices=benchmarks.NAMES)
    parser.add_argument("--policy", required=True, help="pi_0: a directory with params/ and assets/ (an OpenPI step dir)")
    parser.add_argument("--step", type=int, help="pi_0's training step (default: the policy directory's name)")
    parser.add_argument("--rounds", type=int, required=True, help="T")
    parser.add_argument("--run", required=True, help="run directory")
    parser.add_argument("--gpus", required=True, help="comma-separated GPU ids for rollouts and training")
    parser.add_argument("--work-dir", help="job queues and worker logs, best on a local disk (default: <run>/work)")
    parser.add_argument("--seed", type=int, default=7)
    add_arguments(parser)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    run(args)


if __name__ == "__main__":
    main()
