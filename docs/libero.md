# LoopEngine on LIBERO: installation, training and evaluation

LoopEngine post-trains one π0.5 policy jointly on the 40 tasks of LIBERO (Spatial, Object, Goal and Long). This guide
installs the simulator, trains the SFT policy π_0, runs ten rounds of LoopEngine and evaluates a checkpoint. The paper
used two 80 GB GPUs.

## 1. Reference results

Success rate (%) over 40 tasks × 50 initial states, one episode each (2,000 episodes).

| Policy | Checkpoint | Spatial | Object | Goal | Long | Avg. |
|---|---|---:|---:|---:|---:|---:|
| SFT policy π_0 | [Pi05-LIBERO-SFT](https://huggingface.co/bofang1227/Pi05-LIBERO-SFT) | 98.2 | 99.4 | 95.6 | 89.2 | 95.6 |
| LoopEngine π_10 | [LoopEngine-Pi05-LIBERO-Round-10](https://huggingface.co/bofang1227/LoopEngine-Pi05-LIBERO-Round-10) | 100.0 | 100.0 | 100.0 | 98.8 | 99.7 |

## 2. Install the simulator

LIBERO runs in the OpenPI environment of the [installation](../README.md#installation) and renders with MuJoCo's EGL
backend on each worker's GPU. In the OpenPI checkout:

```bash
uv pip install -e third_party/libero robosuite==1.4.0 mujoco==2.3.7 bddl==1.0.1 \
    easydict gym==0.25.2 "imageio[ffmpeg]"
```

## 3. Train the SFT policy

π_0 is OpenPI's `pi05_libero` fine-tuned from `pi05_base` for 5,000 steps, sampling as OpenPI's trainer does. LeRobot
downloads its dataset (`physical-intelligence/libero`) on first use.

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
python -m loopengine.sft --benchmark libero --exp pi05_libero_5k --assets-dir $OPENPI_ROOT/assets
```

π_0 is the step directory `checkpoints/pi05_libero/pi05_libero_5k/5000`. To use the released π_0 instead:

```bash
huggingface-cli download bofang1227/Pi05-LIBERO-SFT --local-dir checkpoints/Pi05-LIBERO-SFT
```

## 4. Run LoopEngine

```bash
python -m loopengine.loop --benchmark libero \
    --policy checkpoints/pi05_libero/pi05_libero_5k/5000 \
    --rounds 10 --run runs/libero --gpus 0,1
```

With the released π_0, pass `--policy checkpoints/Pi05-LIBERO-SFT/5000`. Every round deploys π_k, evaluates it on the
2,000 episodes of the reference results and trains π_{k+1} from its rollouts. [Running LoopEngine](running.md)
describes the flags, the run directory and resuming.

| Setting | Value |
|---|---|
| Initial conditions | 2,000, the 50 LIBERO initial states of each task |
| Rollouts per round | 8,000, K = 4 from each initial condition |
| Evaluation episodes per round | 2,000 |
| Chunk: predicted / executed | 10 / 5 actions |
| Rollout processes per GPU | 4 workers with their own policy |
| Rollouts of a round | about 70 GB, in host memory for training and on disk afterwards |

## 5. Evaluate a checkpoint

`--rounds 0` evaluates the policy given as `--policy` and trains nothing. For the released π_10:

```bash
huggingface-cli download bofang1227/LoopEngine-Pi05-LIBERO-Round-10 \
    --local-dir checkpoints/LoopEngine-Pi05-LIBERO-Round-10
python -m loopengine.loop --benchmark libero \
    --policy checkpoints/LoopEngine-Pi05-LIBERO-Round-10/66475 \
    --rounds 0 --run runs/libero-round-10 --gpus 0,1
```

`runs/libero-round-10/rounds/000/eval/summary.json` holds the success rate overall and per suite.
