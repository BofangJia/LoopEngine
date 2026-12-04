<div align="center">

# LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts

Bofang Jia<sup>1†</sup>, Runxu He<sup>1</sup>, Xinyang Song<sup>1</sup>, Fengyin Ke<sup>1</sup>, Jingbo Gao<sup>1</sup>,
Qi Zhang<sup>1</sup>, Wei Xiao<sup>2</sup>, Zhenyu Wu<sup>3</sup>, Haichao Liu<sup>1</sup>, Haoqian Wang<sup>1</sup>,
Shizhe Zhang<sup>1</sup>, Jingsong Liang<sup>1</sup>, Yingqi Zheng<sup>1</sup>, Peizhi Tang<sup>1</sup>,
Minghui Lin<sup>4</sup>, Yuquan Xue<sup>1</sup>, Xiaofeng Wang<sup>5</sup>, Zheng Zhu<sup>5</sup>, Wanhua Li<sup>1</sup>,
Ziwei Wang<sup>1✉</sup>

<sup>1</sup>Nanyang Technological University, <sup>2</sup>Fudan University,
<sup>3</sup>Beijing University of Posts and Telecommunications, <sup>4</sup>National University of Singapore,
<sup>5</sup>Tsinghua University

<sup>†</sup>Project Lead, <sup>✉</sup>Corresponding Author

Official implementation of **[LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts](https://arxiv.org/abs/2612.06147)**.

[![arXiv](https://img.shields.io/badge/arXiv-2612.06147-b31b1b)](https://arxiv.org/abs/2612.06147)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-ffcc4d)](https://huggingface.co/papers/2612.06147)
[![Project Page](https://img.shields.io/badge/Project-Page-2f6feb)](https://bofangjia.github.io/LoopEngine/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffcc4d)](https://huggingface.co/collections/bofang1227/loopengine)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](LICENSE)

</div>

## News

- **[2026-12-03]** 🚀 **Code and project page released.** Recursive post-training of π0.5 on LIBERO and RoboTwin 2.0,
  with the SFT recipes, the simulator workers and the paper's fixed RoboTwin scenes.
- **[2026-11-29]** 🤗 **Checkpoints released on [Hugging Face](https://huggingface.co/collections/bofang1227/loopengine).** The π0.5 SFT policies and the policies after
  ten rounds of LoopEngine, for LIBERO and RoboTwin 2.0.

## Overview

We introduce **LoopEngine**, a recursive post-training framework that **improves a single generalist robot policy from
both its successful and failed rollouts using only binary task results**.

Each round has four steps: (1) **deployment** of the current policy, recording only whether each rollout succeeded,
(2) **self-imitation** of the successful rollouts, (3) **relative feedback** on the decisions whose result differs from
a cross-round reference, and (4) **redeployment** of the improved policy to collect the next round. LoopEngine raises
the average success rate of π0.5 from **95.6% to 99.7%** on LIBERO and from **83.65% to 89.34%** on RoboTwin 2.0.

This codebase includes:

- **[Recursive post-training](docs/running.md)** of π0.5 (OpenPI, JAX): rollout collection on GPUs, the two training
  stages, evaluation after every round and resumable runs.
- **SFT of π_0 and benchmark protocols** for [LIBERO](docs/libero.md) (40 tasks) and [RoboTwin 2.0](docs/robotwin.md)
  (50 tasks, clean and randomized), with the simulator workers and the paper's fixed RoboTwin scenes.

<p align="center">
  <a href="https://bofangjia.github.io/LoopEngine/"><img src="website/static/img/teaser.webp" alt="LoopEngine recursively improves a generalist robot policy from its deployment rollouts." width="80%"></a>
</p>

## Installation

Requirements: Linux with NVIDIA GPUs of 80 GB (the paper used 2 for LIBERO and 8 for RoboTwin 2.0), with `nvidia-smi`
and `taskset` (util-linux) for the rollout workers.

```bash
git clone https://github.com/BofangJia/LoopEngine.git
```

LoopEngine runs in OpenPI's environment, pinned to the commit of the paper's runs with one patch. `<loopengine>` is
this checkout:

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git && cd openpi
git checkout c23745b5ad24e98f66967ea795a07b2588ed6c79 && git submodule update --init --recursive
git apply <loopengine>/patches/openpi.patch
GIT_LFS_SKIP_SMUDGE=1 uv sync
uv pip install -e <loopengine>
export OPENPI_ROOT=$PWD
source .venv/bin/activate
```

Every `python` command in the guides runs in this environment unless it names RoboTwin's Python. The benchmark guides
install the simulators. OpenPI downloads `pi05_base` and its tokenizer into `$OPENPI_DATA_HOME` (default
`~/.cache/openpi`), and LeRobot keeps datasets in `$HF_LEROBOT_HOME` (default `~/.cache/huggingface/lerobot`).

## Get started

### Recursive post-training

| Benchmark | What is included | Guide |
|---|---|---|
| LIBERO | Simulator installation, SFT of π_0, ten rounds of LoopEngine and evaluation on 40 tasks | [LIBERO guide](docs/libero.md) |
| RoboTwin 2.0 | RoboTwin environment, SFT of π_0, ten rounds of LoopEngine and evaluation on 50 tasks, clean and randomized | [RoboTwin 2.0 guide](docs/robotwin.md) |

### Runs and code

| Topic | What is included | Guide |
|---|---|---|
| Running LoopEngine | Flags, run directory, resuming, evaluating a checkpoint and seeds | [Running guide](docs/running.md) |
| Method and code map | The four steps of a round and where each part of the paper is in the code | [Code map](docs/method.md) |

## Model weights

The checkpoints are on [Hugging Face](https://huggingface.co/collections/bofang1227/loopengine). Each holds OpenPI step
directories, and every step directory is a policy directory (`params/` and `assets/<asset id>/norm_stats.json`).

| Checkpoint | Policy | Step directory | Hugging Face |
|---|---|---|---|
| Pi05-LIBERO-SFT | π_0 on LIBERO | `5000/` | [bofang1227/Pi05-LIBERO-SFT](https://huggingface.co/bofang1227/Pi05-LIBERO-SFT) |
| LoopEngine-Pi05-LIBERO-Round-10 | π_10 on LIBERO, after ten rounds | `66475/` | [bofang1227/LoopEngine-Pi05-LIBERO-Round-10](https://huggingface.co/bofang1227/LoopEngine-Pi05-LIBERO-Round-10) |
| Pi05-RoboTwin-2.0-SFT | π_0 on RoboTwin 2.0 | `epoch2/` (47,462 updates), and `epoch1/` after one epoch | [bofang1227/Pi05-RoboTwin-2.0-SFT](https://huggingface.co/bofang1227/Pi05-RoboTwin-2.0-SFT) |
| LoopEngine-Pi05-RoboTwin-2.0-Round-10 | π_10 on RoboTwin 2.0, after ten rounds | `279276/` | [bofang1227/LoopEngine-Pi05-RoboTwin-2.0-Round-10](https://huggingface.co/bofang1227/LoopEngine-Pi05-RoboTwin-2.0-Round-10) |

The benchmark guides download them, start LoopEngine from π_0 and evaluate π_10:

- [LIBERO downloads and evaluation](docs/libero.md#5-evaluate-a-checkpoint)
- [RoboTwin 2.0 downloads and evaluation](docs/robotwin.md#5-evaluate-a-checkpoint)

## Links

| Resource | Link |
|---|---|
| Paper | [arXiv](https://arxiv.org/abs/2612.06147) · [PDF](https://arxiv.org/pdf/2612.06147) · [Hugging Face paper page](https://huggingface.co/papers/2612.06147) |
| Project page | [bofangjia.github.io/LoopEngine](https://bofangjia.github.io/LoopEngine/) |
| Hugging Face | [LoopEngine collection](https://huggingface.co/collections/bofang1227/loopengine) |

## Documentation

- [LIBERO: installation, training and evaluation](docs/libero.md)
- [RoboTwin 2.0: installation, training and evaluation](docs/robotwin.md)
- [Running LoopEngine: flags, run directory and seeds](docs/running.md)
- [Method and code map](docs/method.md)

## Citation

If you use LoopEngine in your research, please cite our [paper](https://arxiv.org/abs/2612.06147):

```bibtex
@article{jia2026loopengine,
  title  = {LoopEngine: Recursive Self-Improvement of Generalist Robot Policies
            from Deployment Rollouts},
  author = {Jia, Bofang and He, Runxu and Song, Xinyang and Ke, Fengyin and
            Gao, Jingbo and Zhang, Qi and Xiao, Wei and Wu, Zhenyu and
            Liu, Haichao and Wang, Haoqian and Zhang, Shizhe and
            Liang, Jingsong and Zheng, Yingqi and Tang, Peizhi and
            Lin, Minghui and Xue, Yuquan and Wang, Xiaofeng and
            Zhu, Zheng and Li, Wanhua and Wang, Ziwei},
  journal = {arXiv preprint arXiv:2612.06147},
  year   = {2026},
  url    = {https://arxiv.org/abs/2612.06147}
}
```

## License

The code is released under the [Apache-2.0 License](LICENSE). OpenPI, LIBERO and RoboTwin keep their own licenses, and
`patches/` holds our changes to OpenPI and RoboTwin. Model weights, datasets and simulator assets have their own terms.
