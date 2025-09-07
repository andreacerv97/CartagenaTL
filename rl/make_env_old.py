# rl/make_env.py
from __future__ import annotations
import os
import inspect
from dataclasses import dataclass
from typing import Any, Dict

try:
    import gymnasium as gym
except Exception:
    import gym as gym  # type: ignore

import yaml

from rl.wrappers import DiscretizeBoxAction, WarmupMaskingWrapper, RewardMixer


@dataclass
class FlatConfig:
    net_file: str
    route_file: str
    step_length: int
    use_gui: bool
    begin_time: int
    num_seconds: int
    warmup_seconds: int
    min_green: int
    max_green: int
    yellow_time: int
    action_step: float
    action_min: float
    action_max: float
    seed: int
    alpha_queue: float
    beta_wait: float
    max_cycle: int


def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sumo = cfg.get("sumo", {})
    rl = cfg.get("rl", {})
    ep = cfg.get("episode", {})
    misc = cfg.get("misc", {})
    rew = cfg.get("reward", {})

    flat = {
        "net_file": sumo.get("net_file"),
        "route_file": sumo.get("route_file"),
        "step_length": int(sumo.get("step_length", 1)),
        "use_gui": bool(misc.get("use_gui", False)),
        "begin_time": int(ep.get("begin_time", 0)),
        "num_seconds": int(ep.get("num_seconds", 3600)),
        "warmup_seconds": int(ep.get("warmup_seconds", 0)),
        "min_green": int(rl.get("min_green", 10)),
        "max_green": int(rl.get("max_green", 60)),
        "yellow_time": int(rl.get("yellow_time", 3)),
        "action_step": float(rl.get("action_step", 2.5)),
        "action_min": float(rl.get("action_min", 10)),
        "action_max": float(rl.get("action_max", 60)),
        "seed": int(misc.get("seed", 42)),
        "alpha_queue": float(rew.get("alpha_queue", 1.0)),
        "beta_wait": float(rew.get("beta_wait", 1.0)),
        "max_cycle": int(rl.get("max_cycle", 120)),
    }
    for k in ("net_file", "route_file"):
        if not flat[k]:
            raise ValueError(f"Missing `{k}` in YAML under sumo: section.")
    return flat


def _resolve_paths(flat: Dict[str, Any], base_dir: str) -> Dict[str, Any]:
    out = dict(flat)
    out["net_file"] = os.path.join(base_dir, flat["net_file"]).replace("\\", "/")
    out["route_file"] = os.path.join(base_dir, flat["route_file"]).replace("\\", "/")
    return out


def _get_sumo_env_cls():
    from sumo_rl import SumoEnvironment  # type: ignore
    return SumoEnvironment


def _filtered_kwargs(cls, **kwargs) -> Dict[str, Any]:
    """Keep only kwargs accepted by cls.__init__ (robust across versions)."""
    sig = inspect.signature(cls.__init__)
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def make_env(config_path: str, for_training: bool = True):
    """Create and wrap the SUMO-RL v1.4.5 env per our YAML config."""
    base_dir = os.getcwd()
    flat = _resolve_paths(_read_yaml(config_path), base_dir)

    SumoEnvironment = _get_sumo_env_cls()

    # Prepare the most complete kwargs we might want to pass
    desired_kwargs = dict(
        net_file=flat["net_file"],
        route_file=flat["route_file"],
        use_gui=flat["use_gui"],
        begin_time=flat["begin_time"],
        # extend horizon by warm-up during training so simulation covers it
        num_seconds=flat["num_seconds"] + (flat["warmup_seconds"] if for_training else 0),
        min_green=flat["min_green"],
        yellow_time=flat["yellow_time"],
        delta_time=flat["step_length"],
        single_agent=True,  # some versions accept this, others default to single-agent
        seed=flat["seed"],  # some older versions don't accept this
        sumo_params=None,   # some older versions don't accept this
    )

    # Filter to only what this installed version supports
    ctor_k_
