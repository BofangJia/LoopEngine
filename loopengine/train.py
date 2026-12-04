from __future__ import annotations

_CLI_HELP = "One LoopEngine round of policy optimization (paper Sec. 3.4).\n\nFrom the rollouts D_k collected by pi_k: Stage 1 self-imitates the successful decisions S_k and yields\npi_{k+1/2} (its EMA policy); Stage 2 starts there and performs the relative update on C_k; its EMA policy is\npi_{k+1}. Only the action expert theta is updated. The ratio proxy is relative to pi_k in both stages, and each\nstage's trust region is centred on the policy the stage starts from.\n\n    python -m loopengine.train --benchmark libero --policy <pi_k> --step <its step> --rollouts <D_k dir>         [--previous-rollouts <D_{k-1} dir>] --round k --output <pi_{k+1} dir>\n"

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import functools
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Iterator

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

import openpi.models.model as _model
import openpi.training.data_loader as _data_loader
import openpi.training.sharding as sharding
import openpi.transforms as _transforms

from loopengine import advantage, benchmarks, objective, policy, replay
from loopengine.config import LoopEngineConfig, add_arguments, from_arguments


class Decisions:

    def __init__(self, bench: Any, data: dict[str, np.ndarray], data_config: Any, batch_size: int, mesh: Any, seed: int):
        self.bench, self.data, self.batch_size = bench, data, batch_size
        self.sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        self.transform = _transforms.compose([
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ])
        task, episode = data["task_id"], data["episode_id"]
        boundaries = np.flatnonzero(np.diff(task * 1_000_000 + episode)) + 1
        self.rollouts = np.split(np.arange(task.size), boundaries)
        self.rng = np.random.default_rng(seed)

    def _host(self, rows: np.ndarray, signal: np.ndarray, valid: np.ndarray) -> dict:
        samples = [self.transform(self.bench.training_example(self.data, int(row))) for row in rows]
        batch = _data_loader._collate_fn(samples)
        return {
            "observation": {key: value for key, value in batch.items() if key != "actions"},
            "actions": batch["actions"],
            "executed": self.data["executed"][rows].astype(np.int32),
            "signal": signal.astype(np.float32),
            "valid": valid.astype(np.float32),
        }

    def _device(self, batch: dict) -> dict:
        batch = jax.device_put(batch, self.sharding)
        return {**batch, "observation": _model.Observation.from_dict(batch["observation"])}

    def natural(self) -> dict:

        choice = self.rng.choice(len(self.rollouts), self.batch_size, replace=len(self.rollouts) < self.batch_size)
        rows = np.asarray([self.rng.choice(self.rollouts[c]) for c in choice])
        ones = np.ones(self.batch_size, np.float32)
        return self._device(self._host(rows, ones, ones))

    def passes(self, rows: np.ndarray, signal: np.ndarray) -> Iterator[dict]:

        def host(start: int) -> dict:
            count = min(self.batch_size, rows.size - start)
            padded = np.full(self.batch_size, rows[0])
            padded[:count] = rows[start : start + count]
            z = np.zeros(self.batch_size, np.float32)
            z[:count] = signal[start : start + count]
            valid = (np.arange(self.batch_size) < count).astype(np.float32)
            return self._host(padded, z, valid)

        with ThreadPoolExecutor(1) as pool:
            pending = None
            for start in range(0, rows.size, self.batch_size):
                future = pool.submit(host, start)
                if pending is not None:
                    yield self._device(pending.result())
                pending = future
            if pending is not None:
                yield self._device(pending.result())


def update(
    cfg: LoopEngineConfig,
    action_dim: int,
    learning_rate: Callable[[jax.Array], jax.Array],
    tx: optax.GradientTransformation,
    graphdef: nnx.GraphDef,
    backbone: nnx.State,
    collector: nnx.State,
    reference: nnx.State,
    state: dict,
    rng: jax.Array,
    anchor: dict,
    batch: dict,
) -> tuple[dict, dict]:

    collector_model = policy.merge(graphdef, collector, backbone)
    prefix = policy.backbone_prefix(collector_model, batch["observation"])
    anchor_prefix = policy.backbone_prefix(collector_model, anchor["observation"])
    batch_rng, anchor_rng = jax.random.split(rng)
    points = [objective.flow_point(key, batch["actions"]) for key in jax.random.split(batch_rng, cfg.flow_draws)]
    anchor_point = objective.flow_point(anchor_rng, anchor["actions"])

    def flow_loss(model: Any) -> jax.Array:
        velocities = [policy.velocity(model, prefix, p.noisy_actions, p.time) for p in points]
        return objective.flow_loss(velocities, points, batch["executed"], action_dim)

    def anchor_velocity(model: Any) -> jax.Array:
        return policy.velocity(model, anchor_prefix, anchor_point.noisy_actions, anchor_point.time)

    collector_loss = jax.lax.stop_gradient(flow_loss(collector_model))
    reference_velocity = anchor_velocity(policy.merge(graphdef, reference, backbone))

    def loss_fn(theta: nnx.State) -> tuple[jax.Array, dict]:
        model = policy.merge(graphdef, theta, backbone)
        policy_loss, metrics = objective.clipped_objective(
            collector_loss - flow_loss(model), batch["signal"], batch["valid"], clip=cfg.clip
        )
        distance = objective.velocity_distance(anchor_velocity(model), reference_velocity)
        return policy_loss + cfg.penalty * distance / cfg.radius, {**metrics, "policy_loss": policy_loss, "distance": distance}

    (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state["theta"])
    updates, opt_state = tx.update(grads, state["opt"], state["theta"])
    step_size = learning_rate(state["step"])
    theta = optax.apply_updates(state["theta"], jax.tree.map(lambda u: step_size * u, updates))
    ema = jax.tree.map(lambda e, t: cfg.ema_decay * e + (1.0 - cfg.ema_decay) * t, state["ema"], theta)
    ema_distance = objective.velocity_distance(anchor_velocity(policy.merge(graphdef, ema, backbone)), reference_velocity)
    metrics = {**metrics, "loss": loss, "ema_distance": ema_distance, "grad_norm": optax.global_norm(grads),
               "learning_rate": step_size}
    return {"theta": theta, "ema": ema, "opt": opt_state, "step": state["step"] + 1}, metrics


def run_stage(
    step_fn: Callable[[dict, int, dict], tuple[dict, dict]],
    state: dict,
    batches: Iterable[dict],
    *,
    cfg: LoopEngineConfig,
    first_update: int,
    log: Callable[[dict], None],
) -> tuple[dict, dict]:

    recent: deque[float] = deque(maxlen=cfg.stop_window)
    updates, distance, pending, stopped = 0, 0.0, None, False
    for batch in batches:
        state, metrics = step_fn(state, first_update + updates, batch)
        updates += 1
        if pending is not None:
            recent.append(float(pending))
            distance = float(np.mean(recent))
        pending = metrics["ema_distance"]
        if updates % 10 == 0:
            log({key: float(value) for key, value in jax.device_get(metrics).items()} | {"update": first_update + updates})
        if distance >= cfg.radius:
            stopped = True
            break
    if pending is not None:
        recent.append(float(pending))
        distance = float(np.mean(recent))
    return state, {"updates": updates, "stopped_by_trust_region": stopped, "distance": distance}


def train_round(args: argparse.Namespace) -> dict:
    cfg = from_arguments(args)
    bench = benchmarks.get(args.benchmark)
    train_config = bench.train_config()
    started = time.time()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_file = (output / "metrics.jsonl").open("a")

    def log(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    data = replay.load(args.rollouts)
    previous = replay.outcomes(args.previous_rollouts) if args.previous_rollouts else (np.zeros(0, np.int64),) * 3
    plan_seed = args.seed + args.round
    plan = advantage.plan_round(data, advantage.condition_key(previous[0], previous[1]), previous[2], seed=plan_seed)
    logging.info("round %d: %d decisions, %s", args.round, data["task_id"].size, plan.metrics())
    log({"stage": "plan", **plan.metrics()})

    mesh = sharding.make_mesh(jax.device_count())
    norm_stats = policy.load_norm_stats(args.policy, bench.ASSET_ID)
    data_config = dataclasses.replace(train_config.data.create(train_config.assets_dirs, train_config.model), norm_stats=norm_stats)
    decisions = Decisions(bench, data, data_config, cfg.batch_size, mesh, seed=args.seed + 101)

    graphdef, theta, backbone = policy.load_params(args.policy, train_config.model)
    backbone = jax.device_put(backbone, sharding.fsdp_sharding(backbone, mesh))
    theta_sharding = sharding.fsdp_sharding(theta, mesh)
    collector = jax.device_put(theta, theta_sharding)

    tx = train_config.optimizer.create(1.0, weight_decay_mask=None)
    warmup, peak = train_config.lr_schedule.warmup_steps, train_config.lr_schedule.peak_lr
    warmup_schedule = optax.linear_schedule(peak / (warmup + 1), peak, warmup)

    def learning_rate(step: jax.Array) -> jax.Array:
        return cfg.lr_scale * warmup_schedule(step)

    step_fn_jit = jax.jit(
        functools.partial(update, cfg, bench.ACTION_DIM, learning_rate, tx, graphdef), donate_argnums=(3,)
    )
    train_rng = jax.random.split(jax.random.key(args.seed))[0]

    def stage(name: str, reference: nnx.State, state: dict, batches: Iterable[dict], first_update: int) -> tuple[dict, dict]:
        def step_fn(state: dict, index: int, batch: dict) -> tuple[dict, dict]:
            rng = jax.random.fold_in(jax.random.fold_in(train_rng, 5), index)
            with sharding.set_mesh(mesh):
                return step_fn_jit(backbone, collector, reference, state, rng, decisions.natural(), batch)

        state, result = run_stage(step_fn, state, batches, cfg=cfg, first_update=first_update,
                                  log=lambda record: log({"stage": name, **record}))
        log({"stage": name, **result})
        return state, result

    def fresh_state(theta: nnx.State, step: int) -> dict:

        def init(theta: nnx.State) -> dict:
            theta = jax.tree.map(jnp.copy, theta)
            return {"theta": theta, "ema": jax.tree.map(jnp.copy, theta), "opt": tx.init(theta),
                    "step": jnp.asarray(step, jnp.int32)}

        return jax.jit(init, out_shardings=sharding.fsdp_sharding(jax.eval_shape(init, theta), mesh))(theta)

    state = fresh_state(collector, args.step)
    stage1_signal = np.full(plan.success_rows.size, plan.weight, np.float32)
    state, stage1 = stage("stage1", collector, state, decisions.passes(plan.success_rows, stage1_signal), 0)
    stage2 = {"updates": 0, "stopped_by_trust_region": False, "distance": 0.0}
    if plan.relative_rows.size:
        half = state["ema"]
        state = fresh_state(half, int(state["step"]))
        passes = (b for p in range(cfg.stage2_passes) for b in decisions.passes(*plan.stage2_pass(p, plan_seed)))
        state, stage2 = stage("stage2", half, state, passes, stage1["updates"])

    policy.save_policy(output, nnx.state(policy.merge(graphdef, state["ema"], backbone)), norm_stats, bench.ASSET_ID)
    result = {
        "round": args.round, "source_step": args.step, "step": int(state["step"]),
        "stage1": stage1, "stage2": stage2, **plan.metrics(),
        "rollouts": str(args.rollouts), "previous_rollouts": args.previous_rollouts, "config": dataclasses.asdict(cfg),
        "minutes": round((time.time() - started) / 60, 1),
    }
    assert result["step"] == args.step + stage1["updates"] + stage2["updates"]
    (output / "train.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, choices=benchmarks.NAMES)
    parser.add_argument("--policy", required=True, help="pi_k: a policy directory with params/ and assets/")
    parser.add_argument("--step", type=int, required=True, help="pi_k's update count (the learning-rate warm-up reads it)")
    parser.add_argument("--rollouts", required=True, help="directory of D_k's rollout files")
    parser.add_argument("--previous-rollouts", help="directory of D_{k-1}'s rollout files (the cross-round reference)")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", required=True, help="directory for pi_{k+1}")
    add_arguments(parser)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train_round(parser.parse_args())


if __name__ == "__main__":
    main()
