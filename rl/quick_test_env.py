from __future__ import annotations
import argparse

try:
    import gymnasium as gym
except Exception:
    import gym as gym  # type: ignore

from rl.make_env import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--train", action="store_true", help="use training mode (adds warm-up masking)")
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    env = make_env(args.config, for_training=args.train)
    if env is None:
        raise RuntimeError("make_env returned None (unexpected).")

    # Reset FIRST — some SUMO-RL builds initialize spaces on reset
    obs, info = env.reset()
    print("reset_ok; in_warmup:", info.get("in_warmup"))

    # Now it’s safe to print spaces
    try:
        print("obs_space:", env.observation_space)
    except Exception as e:
        print("obs_space: <unavailable before reset?>", repr(e))
    print("act_space:", env.action_space)

    # Show discrete durations for either wrapper
    if hasattr(env, "_vals"):  # Box-discretized path
        print("discrete_durations_s:", getattr(env, "_vals"))
    else:
        durations = getattr(env, "_durations", None)  # binary-scheduler path
        if durations is not None:
            print("scheduled_durations_s:", durations)

    for t in range(args.steps):
        a = env.action_space.sample()  # random action for smoke testing
        obs, r, term, trunc, info = env.step(a)
        print({
            "t": t,
            "chosen_action": int(a) if hasattr(a, "__int__") else a,
            "reward": float(r),
            "in_warmup": bool(info.get("in_warmup")),
            "internal_action": info.get("internal_action"),         # 0=keep, 1=switch (binary-scheduler)
            "scheduled_duration_s": info.get("scheduled_duration_s")
        })
        if term or trunc:
            print("episode finished early (terminated or truncated).")
            break

    env.close()
    print("✅ quick_test_env finished.")


if __name__ == "__main__":
    main()

