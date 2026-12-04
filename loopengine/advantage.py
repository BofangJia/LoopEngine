from __future__ import annotations

from collections.abc import Mapping
import dataclasses

import numpy as np


def relative_advantage(
    condition: np.ndarray,
    success: np.ndarray,
    previous_condition: np.ndarray,
    previous_success: np.ndarray,
) -> np.ndarray:

    current = np.asarray(success, dtype=np.float64)
    keys = np.concatenate([condition, previous_condition]).astype(np.int64)
    _, inverse = np.unique(keys, return_inverse=True)
    totals = np.bincount(inverse, weights=np.concatenate([current, np.asarray(previous_success, np.float64)]))
    counts = np.bincount(inverse).astype(np.float64)
    own = inverse[: current.size]
    others = counts[own] - 1.0
    reference = np.where(others > 0.0, (totals[own] - current) / np.maximum(others, 1.0), current)
    return (current - reference).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class RoundPlan:

    success_rows: np.ndarray
    relative_rows: np.ndarray
    relative_advantage: np.ndarray
    rollout_advantage: np.ndarray
    conditions_with_feedback: int

    @property
    def weight(self) -> float:

        return self.success_rows.size / self.relative_rows.size if self.relative_rows.size else 1.0

    def stage2_pass(self, index: int, seed: int) -> tuple[np.ndarray, np.ndarray]:

        if index == 0:
            return self.relative_rows, self.relative_advantage
        order = np.random.default_rng([seed, index]).permutation(self.relative_rows.size)
        return self.relative_rows[order], self.relative_advantage[order]

    def metrics(self) -> dict[str, float]:
        rollouts = self.rollout_advantage
        return {
            "plan/success_decisions": self.success_rows.size,
            "plan/relative_decisions": self.relative_rows.size,
            "plan/weight": self.weight,
            "plan/conditions_with_feedback": self.conditions_with_feedback,
            "plan/positive_rollouts": int(np.sum(rollouts > 0)),
            "plan/negative_rollouts": int(np.sum(rollouts < 0)),
            "plan/mean_abs_advantage": float(np.mean(np.abs(rollouts))) if rollouts.size else 0.0,
        }


def condition_key(task: np.ndarray, reset_state: np.ndarray) -> np.ndarray:
    assert np.all((0 <= reset_state) & (reset_state < 1000)), "reset_state ids must lie in [0, 1000)"
    return np.asarray(task, np.int64) * 1000 + np.asarray(reset_state, np.int64)


def plan_round(
    rows: Mapping[str, np.ndarray],
    previous_condition: np.ndarray,
    previous_success: np.ndarray,
    *,
    seed: int,
) -> RoundPlan:

    task = np.asarray(rows["task_id"], np.int64)
    episode = np.asarray(rows["episode_id"], np.int64)
    assert np.all((0 <= episode) & (episode < 1_000_000)), "episode ids must lie in [0, 1e6)"
    _, first_row, rollout_of_row = np.unique(task * 1_000_000 + episode, return_index=True, return_inverse=True)
    condition = condition_key(task[first_row], np.asarray(rows["reset_state_id"])[first_row])
    success = np.asarray(rows["success"], np.float64)[first_row]
    advantage = relative_advantage(condition, success, previous_condition, previous_success)

    feedback = advantage != 0.0
    relative_rows = np.flatnonzero(feedback[rollout_of_row])
    relative_rows = relative_rows[np.random.default_rng(seed).permutation(relative_rows.size)]
    success_rows = np.flatnonzero(success[rollout_of_row] == 1.0)
    success_rows = success_rows[np.random.default_rng([seed, 1, 0]).permutation(success_rows.size)]
    return RoundPlan(
        success_rows=success_rows,
        relative_rows=relative_rows,
        relative_advantage=advantage[rollout_of_row[relative_rows]],
        rollout_advantage=advantage[feedback],
        conditions_with_feedback=int(np.unique(condition[feedback]).size),
    )
