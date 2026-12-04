# Method and code map

Each round of LoopEngine has four steps: (1) **deployment** of the current policy π_k, K times from every initial
condition, recording only whether each rollout succeeded, (2) **self-imitation** of every decision of the successful
rollouts (Stage 1), which yields π_{k+1/2}, (3) **relative feedback** from π_{k+1/2} on the decisions whose relative
advantage A = R − R̄ is non-zero, where the cross-round reference R̄ pools the other current results of the condition
with all of its results from the previous round (Stage 2), and (4) **redeployment** of the resulting policy π_{k+1} to
collect the next round.

Both stages maximize a clipped objective on a flow-matching ratio proxy relative to π_k, inside a velocity-space trust
region centred on the stage's starting policy. The EMA policy after Stage 2 is π_{k+1}. Only the action expert of
π0.5 is updated, and no value model or quality scorer is fitted.

## Code map

| Paper | Code |
|---|---|
| Hyperparameters (Table S1) | [`loopengine/config.py`](../loopengine/config.py) |
| S_k, relative advantage with the cross-round reference, C_k, the weight w | [`loopengine/advantage.py`](../loopengine/advantage.py) |
| Flow-matching ratio proxy, clipped objective, velocity distance | [`loopengine/objective.py`](../loopengine/objective.py) |
| One update, the two stages and their stopping rule | [`loopengine/train.py`](../loopengine/train.py) |
| Recursive deployment (Algorithm S1) | [`loopengine/loop.py`](../loopengine/loop.py) |
| π0.5: action expert θ, velocities, checkpoints, sampling | [`loopengine/policy.py`](../loopengine/policy.py) |
| Rollout files of a round | [`loopengine/replay.py`](../loopengine/replay.py) |
| SFT of π_0 | [`loopengine/sft.py`](../loopengine/sft.py) |
| Rollout jobs on GPUs (servers and workers) | [`loopengine/rollout.py`](../loopengine/rollout.py) |
| LIBERO and RoboTwin 2.0 protocols and simulator workers | [`loopengine/benchmarks/`](../loopengine/benchmarks) |
