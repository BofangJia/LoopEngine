# LoopEngine on RoboTwin 2.0: installation, training and evaluation

LoopEngine post-trains one π0.5 policy jointly on the 50 tasks of RoboTwin 2.0, clean and randomized. This guide sets
up the RoboTwin environment, trains the SFT policy π_0, runs ten rounds of LoopEngine and evaluates a checkpoint. The
paper used eight 80 GB GPUs.

## 1. Reference results

Success rate (%) over 50 tasks × 100 evaluation scenes per setting, with unseen textures and instructions, one episode
each (10,000 episodes).

| Policy | Checkpoint | Clean | Randomized | Avg. |
|---|---|---:|---:|---:|
| SFT policy π_0 | [Pi05-RoboTwin-2.0-SFT](https://huggingface.co/bofang1227/Pi05-RoboTwin-2.0-SFT) | 82.78 | 84.52 | 83.65 |
| LoopEngine π_10 | [LoopEngine-Pi05-RoboTwin-2.0-Round-10](https://huggingface.co/bofang1227/LoopEngine-Pi05-RoboTwin-2.0-Round-10) | 88.72 | 89.96 | 89.34 |

## 2. Set up the RoboTwin environment

Requirements: conda, the CUDA 12.1 toolkit (to build cuRobo) and bubblewrap (`apt install bubblewrap`).

RoboTwin 2.0 needs its own environment (Python 3.10, SAPIEN, cuRobo for the scene lists). The setup script clones
RoboTwin at `13c3c47`, applies `patches/robotwin.patch` and installs the packages. From this repository:

```bash
ROBOTWIN_ROOT=<dir> ROBOTWIN_ENV=<conda prefix> CUDA_HOME=<CUDA 12.1> \
    scripts/robotwin/setup_env.sh
ROBOTWIN_ROOT=<dir> <conda prefix>/bin/python scripts/robotwin/download.py assets
export ROBOTWIN_ROOT=<dir> ROBOTWIN_PYTHON=<conda prefix>/bin/python
```

| Variable | |
|---|---|
| `ROBOTWIN_ROOT` | the patched RoboTwin checkout with its assets (required) |
| `ROBOTWIN_PYTHON` | Python of the RoboTwin environment (required) |
| `ROBOTWIN_GL` | optional root of NVIDIA user-space GL libraries (`share/vulkan`, `share/glvnd`, `lib`) |
| `BWRAP` | the bubblewrap binary (default `bwrap`) |
| `ROBOTWIN_SCENES` | another scene list (default: the paper's, shipped with the code) |

The patch selects the background textures per split, lets rollouts run without cuRobo, skips the unused front camera,
renders exact black as near-black, and fixes the object asset order that scene seeds refer to.

## 3. Train the SFT policy

π_0 is `pi05_robotwin` (RoboTwin's `pi05_aloha_full_base`: delta arm joints, absolute grippers) trained on the 50
clean and 500 randomized demos of every task, at batch 256 for two exact epochs: every epoch visits each of the
6,075,103 frames once in a new random order, and its last batch is padded with rows that carry no loss (23,731 updates
per epoch, 47,462 in total).

```bash
python scripts/robotwin/download.py demos <raw dir>
python scripts/robotwin/convert_lerobot.py <raw dir> \
    $HF_LEROBOT_HOME/robotwin2/aloha_agilex_c50_r500
python scripts/robotwin/norm_stats.py assets/pi05_robotwin
python -m loopengine.sft --benchmark robotwin --exp pi05_robotwin_2ep
```

The last two commands run in the same directory: `norm_stats.py` writes `assets/pi05_robotwin/...` and
`loopengine.sft` reads `assets/` (`--assets-dir`) and writes `checkpoints/` (`--checkpoint-dir`) there. π_0 is the
step directory `checkpoints/pi05_robotwin/pi05_robotwin_2ep/47462`. To use the released π_0 instead (its `epoch2/`
holds the policy after 47,462 updates, and `epoch1/` the policy after one epoch):

```bash
huggingface-cli download bofang1227/Pi05-RoboTwin-2.0-SFT --include "epoch2/*" \
    --local-dir checkpoints/Pi05-RoboTwin-2.0-SFT
```

## 4. Run LoopEngine

```bash
python -m loopengine.loop --benchmark robotwin \
    --policy checkpoints/pi05_robotwin/pi05_robotwin_2ep/47462 \
    --rounds 10 --run runs/robotwin --gpus 0,1,2,3,4,5,6,7 --work-dir /local/disk/loopengine
```

With the released π_0, pass `--policy checkpoints/Pi05-RoboTwin-2.0-SFT/epoch2 --step 47462`, since `--step` defaults
to the name of the policy directory. `--work-dir` puts the job queues and worker logs on a local disk. Every round
deploys π_k on the training scenes, evaluates it on the evaluation scenes and trains π_{k+1} from its rollouts.
[Running LoopEngine](running.md) describes the flags, the run directory and resuming.

| Setting | Value |
|---|---|
| Initial conditions | 100 training scenes and 100 evaluation scenes per task and setting |
| Rollouts per round | 40,000, K = 4 from each training scene |
| Evaluation episodes per round | 10,000, unseen textures and instructions |
| Chunk: predicted / executed | 50 / 16 joint targets |
| Rollout processes per GPU | 1 policy server, 9 simulator workers |
| Rollouts of a round | about 200 GB, in host memory for training and on disk afterwards |

The scenes (seed and instruction of each initial condition) are fixed in
[`loopengine/benchmarks/robotwin/scenes.json.gz`](../loopengine/benchmarks/robotwin/scenes.json.gz), and
`scripts/robotwin/build_scenes.py` rebuilds such a list with RoboTwin's expert.

## 5. Evaluate a checkpoint

`--rounds 0` evaluates the policy given as `--policy` and trains nothing. For the released π_10:

```bash
huggingface-cli download bofang1227/LoopEngine-Pi05-RoboTwin-2.0-Round-10 \
    --local-dir checkpoints/LoopEngine-Pi05-RoboTwin-2.0-Round-10
python -m loopengine.loop --benchmark robotwin \
    --policy checkpoints/LoopEngine-Pi05-RoboTwin-2.0-Round-10/279276 \
    --rounds 0 --run runs/robotwin-round-10 --gpus 0,1,2,3,4,5,6,7
```

`runs/robotwin-round-10/rounds/000/eval/summary.json` holds the success rate overall and per setting.
