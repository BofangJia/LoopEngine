from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

LOG_RATIO_LIMIT = 5.0


@dataclasses.dataclass(frozen=True)
class FlowPoint:

    noisy_actions: jax.Array
    time: jax.Array
    target: jax.Array


def flow_point(rng: jax.Array, actions: jax.Array) -> FlowPoint:

    noise_rng, time_rng = jax.random.split(rng)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1.0, actions.shape[:-2]) * 0.999 + 0.001
    t = time[..., None, None]
    return FlowPoint(noisy_actions=t * noise + (1.0 - t) * actions, time=time, target=noise - actions)


def flow_loss(velocities: list[jax.Array], points: list[FlowPoint], executed: jax.Array, action_dim: int) -> jax.Array:

    steps = jnp.arange(velocities[0].shape[1])[None, :] < executed.reshape(-1, 1)
    mask = steps.astype(jnp.float32)[..., None]
    elements = jnp.sum(steps, axis=1).astype(jnp.float32) * action_dim
    per_draw = [
        jnp.sum(jnp.square(v[..., :action_dim] - p.target[..., :action_dim]) * mask, axis=(1, 2)) / jnp.maximum(elements, 1.0)
        for v, p in zip(velocities, points)
    ]
    return jnp.mean(jnp.stack(per_draw), axis=0) * elements


def clipped_objective(
    log_ratio: jax.Array, signal: jax.Array, valid: jax.Array, *, clip: float
) -> tuple[jax.Array, dict[str, jax.Array]]:

    log_ratio = jnp.clip(log_ratio, -LOG_RATIO_LIMIT, LOG_RATIO_LIMIT)
    ratio = jnp.exp(log_ratio)
    surrogate = jnp.minimum(ratio * signal, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * signal)
    count = jnp.maximum(jnp.sum(valid), 1.0)
    measured = jax.lax.stop_gradient(ratio)
    return -jnp.sum(valid * surrogate) / count, {
        "ratio": jnp.sum(valid * measured) / count,
        "clip_fraction": jnp.sum(valid * (jnp.abs(measured - 1.0) > clip)) / count,
        "approx_kl": jnp.sum(valid * jax.lax.stop_gradient(ratio - 1.0 - log_ratio)) / count,
    }


def velocity_distance(velocity: jax.Array, reference: jax.Array) -> jax.Array:

    return jnp.mean(jnp.square(velocity.astype(jnp.float32) - jax.lax.stop_gradient(reference.astype(jnp.float32))))
