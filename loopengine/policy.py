from __future__ import annotations

import fcntl
from pathlib import Path
import tempfile
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
from openpi.models.pi0 import make_attn_mask
import openpi.shared.normalize as _normalize

_ACTION_HEADS = frozenset({"action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"})


def is_action_expert(path: tuple[Any, ...], _value: Any = None) -> bool:

    parts = [str(getattr(part, "key", getattr(part, "name", part))).lower() for part in path]
    if any(part in _ACTION_HEADS for part in parts):
        return True
    return "paligemma" in parts and "llm" in parts and any(part.endswith("_1") for part in parts)


def load_params(policy_dir: str | Path, model_config: _model.BaseModelConfig) -> tuple[nnx.GraphDef, nnx.State, nnx.State]:

    params = _model.restore_params(Path(policy_dir) / "params", restore_type=np.ndarray)
    graphdef, theta, backbone = nnx.split(model_config.load(params), is_action_expert, ...)
    assert jax.tree.leaves(theta), "the action-expert filter selected no parameters"
    assert not any("img" in jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(theta)[0])
    return graphdef, theta, backbone


def load_norm_stats(policy_dir: str | Path, asset_id: str) -> dict[str, _normalize.NormStats]:
    return _normalize.load(Path(policy_dir) / "assets" / asset_id)


def save_policy(policy_dir: str | Path, params: nnx.State, norm_stats: dict[str, _normalize.NormStats], asset_id: str) -> None:
    import orbax.checkpoint as ocp

    policy_dir = Path(policy_dir)
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(policy_dir.resolve() / "params", args=ocp.args.PyTreeSave({"params": params.to_pure_dict()}), force=True)
    _normalize.save(policy_dir / "assets" / asset_id, norm_stats)


def merge(graphdef: nnx.GraphDef, theta: nnx.State, backbone: nnx.State) -> _model.BaseModel:
    model = nnx.merge(graphdef, theta, backbone)
    model.eval()
    return model


def backbone_prefix(model: _model.BaseModel, observation: _model.Observation):

    observation = _model.preprocess_observation(None, observation, train=False)
    tokens, mask, ar = model.embed_prefix(observation)
    positions = jnp.cumsum(mask, axis=1) - 1
    _, kv = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar), positions=positions)
    return observation, mask, jax.tree.map(jax.lax.stop_gradient, kv)


def velocity(model: _model.BaseModel, prefix: tuple, noisy_actions: jax.Array, time: jax.Array) -> jax.Array:

    observation, prefix_mask, kv = prefix
    tokens, suffix_mask, suffix_ar, adarms = model.embed_suffix(observation, noisy_actions, time)
    prefix_attention = jnp.broadcast_to(prefix_mask[:, None, :], (*suffix_mask.shape, prefix_mask.shape[1]))
    attention = jnp.concatenate([prefix_attention, make_attn_mask(suffix_mask, suffix_ar)], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, out), _ = model.PaliGemma.llm(
        [None, tokens], mask=attention, positions=positions, kv_cache=kv, adarms_cond=[None, adarms]
    )
    return model.action_out_proj(out[:, -model.action_horizon :]).astype(jnp.float32)


def load_policy(train_config: Any, policy_dir: str | Path) -> Any:

    from openpi.policies import policy_config

    with open(Path(tempfile.gettempdir()) / "loopengine-policy-load.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return policy_config.create_trained_policy(train_config, policy_dir)


def prepare(policy: Any, example: dict) -> dict:

    return jax.tree.map(lambda x: np.asarray(x)[None], policy._input_transform(example))


def sample_prepared(policy: Any, inputs: dict, noise: np.ndarray) -> np.ndarray:

    actions = policy._sample_actions(
        jax.random.key(0), _model.Observation.from_dict(inputs), noise=np.asarray(noise, np.float32)[None]
    )
    outputs = policy._output_transform({"state": inputs["state"][0], "actions": np.asarray(actions[0])})
    return np.asarray(outputs["actions"], np.float32)


def sample_actions(policy: Any, example: dict, noise: np.ndarray) -> np.ndarray:
    return sample_prepared(policy, prepare(policy, example), noise)


def noise(seed: int, keys: tuple[int, ...], shape: tuple[int, int]) -> np.ndarray:

    state = np.random.SeedSequence([int(seed), *map(int, keys)]).generate_state(1)[0]
    return np.random.default_rng(state).standard_normal(shape).astype(np.float32)
