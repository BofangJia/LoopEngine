# Running LoopEngine

`python -m loopengine.loop` runs T rounds of recursive post-training from an SFT policy π_0 (Algorithm S1 of the
paper). For k = 0, ..., T−1, round k deploys π_k, evaluates it and trains π_{k+1} from its rollouts. π_T is evaluated
at the end. The [LIBERO](libero.md) and [RoboTwin 2.0](robotwin.md) guides give the commands of the paper.

## Policy directories

A policy directory is any directory with `params/` and `assets/<asset id>/norm_stats.json`: an OpenPI step directory
(`checkpoints/<config>/<exp>/<step>`), a step directory of a [released checkpoint](../README.md#model-weights) or a
LoopEngine round policy. Every round normalizes with π_0's statistics.

## Flags

| Flag | |
|---|---|
| `--benchmark` | `libero` or `robotwin` |
| `--policy` | the policy directory of π_0 |
| `--step` | the training step of π_0, from which later policies count their steps (default: the name of the policy directory) |
| `--rounds` | the number of rounds T (`0` evaluates π_0 and trains nothing) |
| `--run` | the run directory |
| `--gpus` | comma-separated GPU ids for rollouts and training |
| `--work-dir` | job queues and worker logs, best on a local disk (default: `<run>/work`) |
| `--seed` | the seed of collection and training (default: 7) |

Every field of `LoopEngineConfig` in [`loopengine/config.py`](../loopengine/config.py), the hyperparameters of
Table S1, is also a flag of the same name, for example `--group-size`, `--clip` and `--radius`.

## Run directory

```text
runs/libero/
├── run.json                       arguments of the command
├── rounds/000/collect/            rollouts of π_0 (an .npz and a .json per job) and summary.json
├── rounds/000/eval/summary.json   evaluation of π_0
├── policies/001/                  π_1: params/, assets/, metrics.jsonl and train.json
├── ...
├── rounds/010/eval/summary.json   evaluation of π_10
└── work/                          job queues and worker logs
```

Rerunning the same command resumes an interrupted run: finished jobs and trained policies are kept. An evaluation
`summary.json` holds the success rate overall and per suite (LIBERO) or setting (RoboTwin 2.0), and every episode.

## Seeds

Flow-sampling noise is a function of (seed, task, rollout, decision). Evaluation uses one fixed seed for every policy,
so all policies are compared under the same noise. Collection uses a new seed for every policy, `--seed` plus 17 times
the policy's training step.
