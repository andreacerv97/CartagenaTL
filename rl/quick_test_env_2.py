# rl/quick_test_env.py
from __future__ import annotations
import argparse
import sys

try:
    import gymnasium as gym
except Exception:
    import gym as gym  # type: ignore

from rl.make_env import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--steps", type=int, default=20, help="how many env steps to run")
    ap.add_argument("--train", action="store_true", help="training mode (warm-up masking ON)")
    args = ap.parse_args()

    try:
        env = make_env(args.config, for_training=args.train)
    except Exception as e:
        print("❌ Could not create SUMO-RL environment.")
        print("   Tips:")
        print("   - Check rl/env_config.yaml (net_file, route_file paths).")
        print("   - SUMO is installed and SUMO_HOME is set.")
        print("   - SUMO-RL==1.4.5 is installed.")
        print("Error:", repr(e))
        sys.exit(1)

    print("✅ Env created.")
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    if hasattr(env, "_vals"):
        print("Discrete durations (s):", getattr(env, "_vals"))

    obs, info = env.reset()
    print("reset() ok. in_warmup:", info.get("in_warmup", None))

    done = False
    truncated = False
    t = 0
    while t < args.steps and not (done or truncated):
        a = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(a)
        dur = None
        if hasattr(env, "_vals"):
            try:
                dur = float(getattr(env, "_vals")[int(a)])
            except Exception:
                dur = None
        print({
            "t": t + 1,
            "action_idx": int(a) if hasattr(a, "__int__") else a,
            "duration_s": dur,
            "reward": float(reward),
            "in_warmup": bool(info.get("in_warmup", False)),
        })
        t += 1

    env.close()
    print("✅ quick_test_env finished after", t, "steps.")


if __name__ == "__main__":
    main()

