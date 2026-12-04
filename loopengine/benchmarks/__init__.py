import importlib
from types import ModuleType

NAMES = ("libero", "robotwin")


def get(name: str) -> ModuleType:
    assert name in NAMES, f"unknown benchmark {name!r}; expected one of {NAMES}"
    return importlib.import_module(f"loopengine.benchmarks.{name}")
