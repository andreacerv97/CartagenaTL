# rl/eval_ppo.py
from __future__ import annotations
import os
import re
import glob
import argparse
from pathlib import Path

try:
    import gymnasium as gym  # noqa
except Exception:
    import gym as gym  # type: ignore

from stable_baselines3 import PPO
from rl.make_env import make_env


def resolve_model_path(p: str) -> str:
    cand = Path(p)
    if cand.is_file():
        return str(cand)
    if cand.suffix.lower() != ".zip":
        z = cand.with_suffix(cand.suffix + ".zip")
        if z.is_file():
            return str(z)
    if cand.is_dir():
        zips = sorted(glob.glob(str(cand / "*.zip")))
        if len(zips) == 1:
            return zips[0]
    parent = cand if cand.is_dir() else cand.parent
    avail = "\n  - " + "\n  - ".join(sorted(glob.glob(str(parent / '*.zip'))))
    raise FileNotFoundError(f"Could not resolve model from '{p}'. Available under {parent}:{avail}")


def infer_run_name(model_path: str) -> str:
    name = Path(model_path).name.lower()
    if "best_model" in name:
        return "ppo_best"
    m = re.search(r"_(\d+)_steps(?:\.zip)?$", name)
    return f"ppo_{m.group(1)}" if m else "ppo_eval"


def build_sumo_output_flags(outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    return [
        "--tripinfo-output", os.path.join(outdir, "tripinfo.xml"),
        "--summary-output",  os.path.join(outdir, "summary.xml"),
        "--queue-output",    os.path.join(outdir, "queue.xml"),
        "--queue-output.period", "120",
        "--no-step-log", "true",
        "--no-warnings", "true",
    ]


def run_episode(env, model):
    obs, info = env.reset()
    done = False
    truncated = False
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", default="runs/eval")
    ap.add_argument("--full-day", action="store_true")
    ap.add_argument("--begin", type=int, default=None)
    ap.add_argument("--seconds", type=int, default=None)
    ap.add_argument("--minutes", type=int, default=None)
    args = ap.parse_args()

    model_path = resolve_model_path(args.model)
    run_name = args.run_name or infer_run_name(model_path)
    outdir = os.path.join(args.out_root, run_name)
    flags = build_sumo_output_flags(outdir)

    begin_override = args.begin
    duration_override = args.seconds if args.seconds is not None else (args.minutes * 60 if args.minutes else None)
    if args.full_day:
        begin_override = 0
        duration_override = 86_400

    # Build env with output flags baked in
    env = make_env(
        args.config,
        for_training=False,
        full_day=args.full_day,
        begin_override=begin_override,
        duration_override=duration_override,
        extra_sumo_args=flags,
    )

    model = PPO.load(model_path)
    run_episode(env, model)

    print("✅ Evaluation finished. Files written to:")
    print(" -", os.path.join(outdir, "tripinfo.xml"))
    print(" -", os.path.join(outdir, "summary.xml"))
    print(" -", os.path.join(outdir, "queue.xml"))


if __name__ == "__main__":
    main()
