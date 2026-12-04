from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import zipfile

import numpy as np

COLUMNS = {
    "task_id": np.int64,
    "episode_id": np.int64,
    "reset_state_id": np.int64,
    "chunk_index": np.int64,
    "success": np.float32,
    "executed": np.int64,
    "state": np.float32,
    "actions": np.float32,
    "prompt": np.str_,
}
_THREADS = 16


def rollout_rows(steps: list[dict], *, task_id: int, episode_id: int, reset_state_id: int, success: bool) -> list[dict]:

    return [
        {**step, "task_id": task_id, "episode_id": episode_id, "reset_state_id": reset_state_id,
         "chunk_index": index, "success": float(success)}
        for index, step in enumerate(steps)
    ]


def save(path: str | Path, rows: list[dict], image_columns: tuple[str, ...]) -> None:

    columns = {name: np.asarray([row[name] for row in rows], dtype=dtype) for name, dtype in COLUMNS.items()}
    columns.update({name: np.stack([row[name] for row in rows]).astype(np.uint8) for name in image_columns})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, values in columns.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, values, allow_pickle=False)
    os.replace(partial, path)


def _layout(path: Path) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    with zipfile.ZipFile(path) as archive:
        layout = {}
        for info in archive.infolist():
            with archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                shape, _, dtype = np.lib.format._read_array_header(member, version)
            layout[info.filename.removesuffix(".npy")] = (shape, dtype)
        return layout


def _key(path: Path) -> np.ndarray:

    with np.load(path) as part:
        return (part["task_id"] * 1_000_000 + part["episode_id"]) * 10_000 + part["chunk_index"]


def load(directory: str | Path) -> dict[str, np.ndarray]:

    parts = sorted(Path(directory).glob("*.npz"))
    assert parts, f"no rollout files in {directory}"
    with ThreadPoolExecutor(_THREADS) as pool:
        layouts = list(pool.map(_layout, parts))
        keys = list(pool.map(_key, parts))
    order = np.argsort(np.concatenate(keys), kind="stable")
    assert np.all(np.diff(np.concatenate(keys)[order]) > 0), f"duplicate decisions in {directory}"
    destination = np.empty_like(order)
    destination[order] = np.arange(order.size)
    starts = np.cumsum([0] + [key.size for key in keys])
    first = layouts[0]
    data = {name: np.empty((order.size, *shape[1:]), dtype=dtype) for name, (shape, dtype) in first.items()}
    data["prompt"] = np.empty(order.size, dtype=np.result_type(*(layout["prompt"][1] for layout in layouts)))

    def fill(index: int) -> None:
        with np.load(parts[index]) as part:
            rows = destination[starts[index] : starts[index + 1]]
            for name in data:
                data[name][rows] = part[name]

    with ThreadPoolExecutor(_THREADS) as pool:
        list(pool.map(fill, range(len(parts))))
    return data


def outcomes(directory: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    task, reset, success = [], [], []
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path) as part:
            first = part["chunk_index"] == 0
            task.append(part["task_id"][first])
            reset.append(part["reset_state_id"][first])
            success.append(part["success"][first])
    return np.concatenate(task), np.concatenate(reset), np.concatenate(success)
