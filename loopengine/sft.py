from __future__ import annotations

_CLI_HELP = "Supervised fine-tuning of pi_0 from pi05_base, with OpenPI's model, optimizer and checkpoints.\n\n    python -m loopengine.sft --benchmark libero --exp pi05_libero_5k          # 5,000 steps\n    python -m loopengine.sft --benchmark robotwin --exp pi05_robotwin_2ep     # 2 epochs at batch 256 (8 GPUs)\n\nRoboTwin's SFT passes over the data in exact epochs: each epoch visits every frame once in a new random order, and\nits incomplete last batch is filled with padding rows that carry no loss (6,075,103 frames: 23,731 updates per\nepoch, the last with 223 frames and 33 padding rows). LIBERO's SFT samples as OpenPI's trainer does, dropping the\nincomplete last batch of each epoch. Checkpoints are written every save_interval steps, at every epoch end and at\nthe last step; <checkpoint dir>/<config>/<exp>/<step> is a LoopEngine policy directory.\n\nNeeds OPENPI_ROOT (its scripts/train.py provides logging, W&B and the initial train state), the LeRobot dataset\nunder HF_LEROBOT_HOME and its norm stats under <assets dir>/<config>/<asset id>.\n"

import argparse
import dataclasses
import functools
import importlib.util
import logging
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any, Iterator

from flax import nnx
import flax.training.common_utils as common_utils
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

import openpi.training.data_loader as _data_loader
import openpi.models.model as _model
import openpi.training.checkpoints as _checkpoints
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import wandb

from loopengine import benchmarks

RECIPES = {"libero": {"steps": 5_000, "exact_epochs": False}, "robotwin": {"epochs": 2, "exact_epochs": True}}


def epoch_batches(dataset: Any, batch_size: int, *, seed: int, num_workers: int, drop_last: bool) -> Iterator[dict]:

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        multiprocessing_context=multiprocessing.get_context("spawn") if num_workers > 0 else None,
        persistent_workers=num_workers > 0, collate_fn=_data_loader._collate_fn,
        worker_init_fn=_data_loader._worker_init_fn, drop_last=drop_last, generator=generator,
    )
    while True:
        for batch in loader:
            count = len(batch["actions"])
            batch = jax.tree.map(lambda x: np.pad(x, [(0, batch_size - count)] + [(0, 0)] * (x.ndim - 1)), batch)
            yield {**batch, "valid": np.arange(batch_size) < count}


class Loader:

    def __init__(self, config: Any, data_sharding: jax.sharding.Sharding, *, exact_epochs: bool) -> None:
        self._data_config = config.data.create(config.assets_dirs, config.model)
        dataset = _data_loader.create_torch_dataset(self._data_config, config.model.action_horizon, config.model)
        self.dataset = _data_loader.transform_dataset(dataset, self._data_config)
        self.updates_per_epoch = math.ceil(len(self.dataset) / config.batch_size)
        self._batches = epoch_batches(self.dataset, config.batch_size, seed=config.seed, num_workers=config.num_workers,
                                      drop_last=not exact_epochs)
        self._sharding = data_sharding

    def data_config(self) -> Any:
        return self._data_config

    def __iter__(self) -> Iterator[tuple]:
        for batch in self._batches:
            batch = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
            yield _model.Observation.from_dict(batch), batch["actions"], batch["valid"]


def train_step(config: Any, rng: jax.Array, state: training_utils.TrainState, batch: tuple) -> tuple[Any, dict]:

    observation, actions, valid = batch
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model: _model.BaseModel) -> jax.Array:
        chunked = model.compute_loss(jax.random.fold_in(rng, state.step), observation, actions, train=True)
        per_sample = jnp.mean(chunked, axis=tuple(range(1, chunked.ndim)))
        return jnp.sum(per_sample * valid) / jnp.sum(valid)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(model)
    params = state.params.filter(config.trainable_filter)
    updates, opt_state = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=opt_state)
    if state.ema_decay is not None:
        ema = jax.tree.map(lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params)
        new_state = dataclasses.replace(new_state, ema_params=ema)
    return new_state, {"loss": loss, "grad_norm": optax.global_norm(grads), "valid_samples": jnp.sum(valid)}


def train(config: Any, recipe: dict) -> None:
    spec = importlib.util.spec_from_file_location("openpi_train", Path(os.environ["OPENPI_ROOT"]) / "scripts/train.py")
    openpi_train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(openpi_train)
    openpi_train.init_logging()
    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = Loader(config, data_sharding, exact_epochs=recipe["exact_epochs"])
    if "epochs" in recipe:
        config = dataclasses.replace(config, num_train_steps=recipe["epochs"] * loader.updates_per_epoch,
                                     keep_period=loader.updates_per_epoch)
    else:
        config = dataclasses.replace(config, num_train_steps=recipe["steps"])
    logging.info("%d frames, %d updates per epoch, %d updates", len(loader.dataset), loader.updates_per_epoch, config.num_train_steps)
    manager, _ = _checkpoints.initialize_checkpoint_dir(config.checkpoint_dir, keep_period=config.keep_period,
                                                        overwrite=config.overwrite, resume=False)
    openpi_train.init_wandb(config, resuming=False, enabled=config.wandb_enabled)
    state, state_sharding = openpi_train.init_train_state(config, init_rng, mesh, resume=False)
    step = jax.jit(functools.partial(train_step, config), in_shardings=(replicated, state_sharding, data_sharding),
                   out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    batches, infos = iter(loader), []
    for current in range(1, config.num_train_steps + 1):
        with sharding.set_mesh(mesh):
            state, info = step(train_rng, state, next(batches))
        infos.append(info)
        if current % config.log_interval == 0:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            logging.info("step %d: %s", current, ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            wandb.log(reduced, step=current)
            infos = []
        epoch_end = config.keep_period and current % config.keep_period == 0
        if current % config.save_interval == 0 or epoch_end or current == config.num_train_steps:
            _checkpoints.save_state(manager, state, loader, current)
    manager.wait_until_finished()
    wandb.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, choices=benchmarks.NAMES)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--assets-dir", default="assets")
    args = parser.parse_args()
    config = dataclasses.replace(
        benchmarks.get(args.benchmark).train_config(), exp_name=args.exp, checkpoint_base_dir=args.checkpoint_dir,
        assets_base_dir=args.assets_dir, fsdp_devices=jax.device_count(),
    )
    train(config, RECIPES[args.benchmark])


if __name__ == "__main__":
    main()
