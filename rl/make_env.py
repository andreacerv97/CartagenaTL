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

VERBOSE = True  # flip to False later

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
        "reward_scale": float(rew.get("scale", 1.0)),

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
    sig = inspect.signature(cls.__init__)
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def make_env(
    config_path: str,
    for_training: bool = True,
    full_day: bool = False,
    begin_override: int | None = None,
    duration_override: int | None = None,
    extra_sumo_args: list[str] | None = None,   # NEW
):
    """
    Build a SUMO-RL v1.4.5 environment with our wrappers.

    New:
      - full_day: force 24h eval (0..86400) with no warm-up
      - begin_override / duration_override: custom eval windows
      - extra_sumo_args: CLI flags passed at CONSTRUCTION TIME via sumo_params
    """
    import gymnasium as gym  # safe import
    from rl.wrappers import RewardMixer, WarmupMaskingWrapper, DiscretizeBoxAction

    base_dir = os.getcwd()
    flat = _resolve_paths(_read_yaml(config_path), base_dir)
    if VERBOSE:
        print("[make_env] config loaded:", flat)

    # ----- derive/override timing BEFORE ctor -----
    begin_time = int(flat["begin_time"])
    num_seconds = int(flat["num_seconds"])
    warmup_seconds = int(flat.get("warmup_seconds", 0))

    if not for_training and full_day:
        begin_time = 0
        num_seconds = 86_400
        warmup_seconds = 0

    if not for_training and begin_override is not None:
        begin_time = int(begin_override)
    if not for_training and duration_override is not None:
        num_seconds = int(duration_override)
        warmup_seconds = 0  # no warm-up during eval windows

    SumoEnvironment = _get_sumo_env_cls()

    desired_kwargs = dict(
        net_file=flat["net_file"],
        route_file=flat["route_file"],
        use_gui=flat["use_gui"],
        begin_time=begin_time,
        num_seconds=num_seconds + (warmup_seconds if for_training else 0),
        min_green=flat["min_green"],
        yellow_time=flat["yellow_time"],
        delta_time=flat["step_length"],
        single_agent=True,
        seed=flat["seed"],
        # ✅ pass our output flags now so SUMO uses them
        sumo_params=extra_sumo_args or None,
    )
    ctor_kwargs = _filtered_kwargs(SumoEnvironment, **desired_kwargs)
    if VERBOSE:
        print("[make_env] ctor kwargs:", ctor_kwargs)

    env = SumoEnvironment(**ctor_kwargs)
    assert env is not None, "[make_env] constructor returned None (unexpected)."

    if VERBOSE:
        try:
            print("[make_env] raw action_space:", env.action_space)
            print("[make_env] raw observation_space:", getattr(env, "observation_space", "<maybe set on reset>"))
        except Exception as e:
            print("[make_env] could not read spaces before reset:", repr(e))

    # Reward shaping / scaling
    env = RewardMixer(env, alpha=flat["alpha_queue"], beta=flat["beta_wait"], scale=flat.get("reward_scale", 1.0))

    # Warm-up masking (training only)
    if for_training and flat["warmup_seconds"] > 0:
        env = WarmupMaskingWrapper(env, warmup_seconds=flat["warmup_seconds"], delta_time=flat["step_length"])

    # Action wrapping
    if isinstance(env.action_space, gym.spaces.Box):
        if VERBOSE:
            print("[make_env] wrapping: DiscretizeBoxAction (10–60 in steps of", flat["action_step"], ")")
        env = DiscretizeBoxAction(env, flat["action_min"], flat["action_max"], step=flat["action_step"])
    elif isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 2:
        if VERBOSE:
            print("[make_env] wrapping: DurationSchedulerForBinary (keep/switch) with durations aligned to delta_time")
        from rl.wrappers import DurationSchedulerForBinary
        durations = list(range(int(max(10, flat["min_green"])),
                               int(flat["max_green"]) + 1,
                               int(max(1, flat["step_length"]))))
        env = DurationSchedulerForBinary(env, durations_s=[float(d) for d in durations], delta_time=flat["step_length"])
        setattr(env, "_durations", [float(d) for d in durations])
    else:
        raise TypeError(
            f"Unsupported action_space {env.action_space!r}. Expected Box (duration) or Discrete(2) (keep/switch)."
        )

    if VERBOSE:
        print("[make_env] wrapped action_space:", env.action_space)

    return env



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()

    e = make_env(args.config, for_training=args.train)
    print("Observation space (after wrap):", getattr(e, "observation_space", "<maybe set on reset>"))
    print("Action space (after wrap):", e.action_space)
    if hasattr(e, "_vals"):
        print("Discrete durations (s):", getattr(e, "_vals"))
    elif hasattr(e, "_durations"):
        print("Scheduled durations (s):", getattr(e, "_durations"))
    e.close()
    print("✅ make_env sanity check completed.")
