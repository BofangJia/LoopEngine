from __future__ import annotations

import argparse
import dataclasses


@dataclasses.dataclass(frozen=True)
class LoopEngineConfig:
    group_size: int = 4
    flow_draws: int = 2
    clip: float = 0.2
    penalty: float = 0.1
    radius: float = 2.5e-4
    stop_window: int = 50
    ema_decay: float = 0.999
    stage2_passes: int = 4
    batch_size: int = 64
    lr_scale: float = 0.2


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for field in dataclasses.fields(LoopEngineConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)


def from_arguments(args: argparse.Namespace) -> LoopEngineConfig:
    return LoopEngineConfig(**{field.name: getattr(args, field.name) for field in dataclasses.fields(LoopEngineConfig)})


def to_arguments(config: LoopEngineConfig) -> list[str]:
    return [f"--{name.replace('_', '-')}={value}" for name, value in dataclasses.asdict(config).items()]
