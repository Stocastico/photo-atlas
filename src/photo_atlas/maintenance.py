"""Cross-process exclusion for catalog and filesystem maintenance."""

from collections.abc import Callable
from functools import wraps
from typing import Concatenate, ParamSpec, TypeVar

from filelock import FileLock

from .config import AtlasConfig

P = ParamSpec("P")
R = TypeVar("R")


def exclusive(
    fn: Callable[Concatenate[AtlasConfig, P], R],
) -> Callable[Concatenate[AtlasConfig, P], R]:
    @wraps(fn)
    def run(config: AtlasConfig, *args: P.args, **kwargs: P.kwargs) -> R:
        config.home.mkdir(parents=True, exist_ok=True)
        with FileLock(config.home / "maintenance.lock", timeout=2):
            return fn(config, *args, **kwargs)

    return run
